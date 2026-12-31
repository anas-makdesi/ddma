"""Temporal-logic control of discrete-time piecewise-affine systems through a finite control
abstraction (Yordanov, Tůmová, Černá, Barnat and Belta 2012, as presented in Belta,
Yordanov and Aydin Gol 2017, Ch. 6 and 9).

Source: `yordanov2012temporal` (IEEE TAC 57(6), 2012); the text followed here, statement by
statement, is the book version `belta2017formal`, Ch. 9 (Def. 6.2, 6.6, 9.1-9.4, eqs.
(9.1)-(9.16), Props. 9.1-9.6, Alg. 17, Remark 9.1, Examples 9.2-9.4). Theory register:
R-0048 (published, with the [elementary] ddma steps written out on its page).

**System** (:class:`PWASystem`, Def. 6.2): regions :math:`X_l`, :math:`l \\in L`, polytopes
that tile the polytope :math:`X` (the book takes them open and ignores their boundaries,
Sec. 6.3; ddma stores their closures), and in region :math:`l`

.. math:: x(k+1) = A_l x(k) + B_l u(k) + c_l \\; [+\\, w(k)], \\qquad u(k) \\in U,

with :math:`U` a polytope. The additive disturbance :math:`w(k) \\in W` (a polytope) is a
ddma extension [elementary, R-0048]: every set below is computed with
:math:`A_l X_l + c_l \\oplus W` in place of :math:`A_l X_l + c_l`; :math:`W = \\{0\\}` is
the book's fixed-parameter system.

**Control abstraction** (:func:`control_abstraction`, Sec. 9.1, Alg. 17). States are the
regions. At region :math:`l`, the inputs that keep the whole region in :math:`X` are
:math:`\\Sigma^l = \\{u \\in U : B_l u \\in X \\ominus (A_l X_l + c_l \\oplus W)\\}`
(Prop. 9.1), the inputs that can lead into region :math:`l'` are
:math:`U^{X_l \\to X_{l'}} = \\{u : B_l u \\in X_{l'} \\oplus (-(A_l X_l + c_l \\oplus
W))\\}` (Prop. 9.2, the hull of the vertex differences (9.13) is this Minkowski sum), and
the inputs that lead exactly into the set of regions :math:`C` are
:math:`U_l^C = \\Sigma^l \\cap \\bigcap_{l' \\in C} U^{X_l \\to X_{l'}} \\setminus
\\bigcup_{l' \\notin C} U^{X_l \\to X_{l'}}` (Prop. 9.3, (9.16); the book's formula omits
:math:`\\Sigma^l`, which Alg. 17 implies), a finite union of polytopes. ddma computes all
non-empty :math:`U_l^C` at once by splitting :math:`\\Sigma^l` along each
non-empty :math:`U^{X_l \\to X_{l'}} \\cap \\Sigma^l` in turn, however thin (pieces with no
interior are dropped), instead of
enumerating the subsets :math:`C` of Alg. 17 line 5; both give the same non-empty sets.
An input region enters the abstraction when the largest Chebyshev ball of one of its pieces
has radius :math:`r > \\varepsilon` (Alg. 17 line 7; Def. A.9; a radius equal to
:math:`\\varepsilon` up to rounding is not larger); its abstract input is that
ball's centre :math:`c(U_l^C)`, and any concrete input within distance :math:`\\varepsilon`
of it leads only into regions of :math:`C` ((9.4)). Regions without inputs are removed
recursively with the inputs that may lead into them (line 13), and an input whose successor
set contains that of another input of the same kind (stuttering or not) is dropped
(Remark 9.1).

**Stuttering** (Sec. 9.3, Def. 9.2). An input region with :math:`l \\in C` is stuttering
when no input sequence from it keeps the state in :math:`X_l` forever; it is recognised
when :math:`0 \\notin \\operatorname{hull}\\{(A_l - I)v_x + B_l v_u + c_l [+ v_w]\\}`
(Prop. 9.5, "if" direction; ddma solves the separating-hyperplane LP: maximize :math:`t`
with :math:`a^\\top z \\ge t` on all those points, :math:`\\|a\\|_\\infty \\le 1`; the
margin :math:`\\min_z a^\\top z` is recomputed for the LP's :math:`a`, stuttering when it
exceeds :math:`10^{-9}` times the region's scale). Otherwise a stuttering subset
:math:`\\hat U_l^C = \\{u \\in U_l^C : a^\\top(B_l u + (A_l - I)v + c_l [+ v_w]) > 0\\
\\forall v\\}` (Prop. 9.6) is tried for several directions :math:`a` (the book gives no rule
for choosing them; ddma uses evenly spaced directions in the plane and
seeded random unit vectors otherwise, plus the LP direction at the region's centre input),
and the one with the largest Chebyshev radius enters as an extra stuttering input when its
radius exceeds :math:`\\varepsilon`. ddma asks :math:`a^\\top z \\ge \\delta` with a small
:math:`\\delta > 0`: Prop. 9.6 with a strict inequality and no margin is false (the
method page's Known issues), with the margin it holds (new, reviewed (R-0049)).

**Synthesis** (:func:`synthesize`, Sec. 9.2 and 5.1). A deterministic automaton
(:class:`ddma.core.Automaton`, any Emerson-Lei acceptance; e.g. a Rabin automaton of the LTL
formula) reads the word of regions :math:`l_0 l_1 \\dots`; propositions are sets of regions.
The game: the controller picks an abstract input at the current region, the environment a
successor region in its :math:`C`. Stuttering enters through ddma's encoding (new, reviewed
(R-0049)) instead of the book's modified attractors (Defs. 9.3-9.4): a controller vertex
remembers the stuttering input that has just looped at the region, every move except
repeating that input on that loop carries an extra colour ``change``, and the winning
condition is the automaton's condition *or* ``Fin(change)``. A play with finitely many
``change`` edges stays forever in one region under one stuttering input, which no concrete
trajectory does (Def. 9.2), so such plays may be counted as won; the game is solved by
:func:`ddma.synthesis.games.solve_emerson_lei`. The controller (Def. 9.1) reads the region of the
state, keeps the automaton state and that one stuttering memory, and applies the centre of
the chosen input region; by Prop. 9.4 the closed loop satisfies the specification from every
state of a winning region, for every input perturbation of size below :math:`\\varepsilon`,
as long as no state lies on a region boundary (the book's standing assumption, Sec. 6.3).
"""

# ruff: noqa: E741  (l is the region index, as in the source's notation)

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.geometry.polytope import Polytope, as_polytope
from ..core.goal.automata import Acceptance, Automaton
from ..core.guarantee.guarantees import Assumption, SpecificationSatisfied
from ..synthesis.games import Arena, GameSolution, solve_emerson_lei

__all__ = [
    "ControlInput",
    "EuclideanBall",
    "InputBall",
    "RegionMembership",
    "PWAControlAbstraction",
    "PWAController",
    "PWASystem",
    "control_abstraction",
    "synthesize",
]

BOOK = "belta2017formal"
PAPER = "yordanov2012temporal"


# ----------------------------------------------------------------------------- system


class PWASystem:
    """A discrete-time piecewise-affine control system (`belta2017formal`, Def. 6.2), with
    an optional additive disturbance (ddma extension, R-0048).

    - ``regions``: list of bounded full-dimensional polytopes (or boxes) :math:`X_l` that
      tile ``domain`` (their interiors are disjoint and their union is the domain);
    - ``A``, ``B``, ``c``: one matrix (n, n), (n, m) and vector (n,) per region, or a single
      one for all regions;
    - ``U``: the input polytope (bounded, dimension m);
    - ``W``: the disturbance polytope (dimension n) or ``None`` (no disturbance);
    - ``domain``: the polytope :math:`X`; default: the hull of all region vertices, checked
      to have the regions' total volume (so the union is convex). That check assumes, and
      nothing checks, that the regions' interiors are disjoint (a precondition).
    """

    def __init__(self, regions, A, B, c=None, U=None, W=None, domain=None, names=None):
        self.regions = [as_polytope(R) for R in regions]
        if not self.regions:
            raise ValueError("a PWA system needs at least one region")
        n = self.regions[0].dim
        L = len(self.regions)
        for R in self.regions:
            if R.dim != n:
                raise ValueError("all regions need the same dimension")
            if not R.is_bounded() or R.is_empty():
                raise ValueError("regions must be bounded and non-empty")

        def per_region(M, shape, what):
            M = np.asarray(M, float)
            if M.shape == shape:
                return np.broadcast_to(M, (L,) + shape).copy()
            if M.shape == (L,) + shape:
                return M.copy()
            raise ValueError(f"{what} must have shape {shape} or {(L,) + shape}")

        self.A = per_region(A, (n, n), "A")
        Bm = np.asarray(B, float)
        if Bm.ndim == 1:  # one input: a column
            Bm = Bm.reshape(n, 1)
        m = Bm.shape[-1]
        self.B = per_region(Bm, (n, m), "B")
        self.c = per_region(np.zeros(n) if c is None else c, (n,), "c")
        if U is None:
            raise ValueError("U (the input polytope) is required")
        self.U = as_polytope(U)
        if self.U.dim != m or not self.U.is_bounded() or self.U.is_empty():
            raise ValueError(f"U must be a bounded non-empty polytope of dimension {m}")
        self.W = None if W is None else as_polytope(W)
        if self.W is not None and (self.W.dim != n or not self.W.is_bounded()):
            raise ValueError(f"W must be a bounded polytope of dimension {n}")
        if domain is None:
            domain = Polytope.from_vertices(np.vstack([R.vertices() for R in self.regions]))
            vol = sum(R.volume() for R in self.regions)
            if abs(domain.volume() - vol) > 1e-6 * max(1.0, vol):
                raise ValueError(
                    "the regions' union is not convex: pass the polytope domain explicitly"
                )
        self.domain = as_polytope(domain)
        self.names = list(names) if names is not None else [str(i) for i in range(L)]
        self._HR = [(R.H, R.k) for R in self.regions]

    @classmethod
    def from_grid(cls, edges, A, B, c=None, U=None, W=None):
        """Regions = the boxes of the product grid with coordinate ``edges`` (one increasing
        array per state axis); region ``l`` has grid index ``np.unravel_index(l, shape)``
        (first axis slowest). ``A``, ``B``, ``c`` as in the constructor, or callables of the
        grid index tuple returning that region's matrix."""
        edges = [np.asarray(e, float) for e in edges]
        shape = tuple(len(e) - 1 for e in edges)
        regions, idx = [], []
        for t in np.ndindex(*shape):
            lo = [e[i] for e, i in zip(edges, t)]
            hi = [e[i + 1] for e, i in zip(edges, t)]
            regions.append(Polytope.from_box(Box(np.array(lo), np.array(hi))))
            idx.append(t)

        def gather(M):
            return np.stack([np.asarray(M(t), float) for t in idx]) if callable(M) else M

        lo = np.array([e[0] for e in edges])
        hi = np.array([e[-1] for e in edges])
        sysm = cls(regions, gather(A), gather(B), None if c is None else gather(c), U, W,
                   domain=Polytope.from_box(Box(lo, hi)))  # fmt: skip
        sysm.grid_edges = edges
        return sysm

    @property
    def modes(self):
        """The regions as the core mode set :math:`\\mathcal M` (named by :attr:`names`)."""
        from ..core import Modes

        return Modes(self.names)

    def to_system(self, name: str = ""):
        """The record of this system in the core: a :class:`ddma.core.PiecewiseSystem`
        whose mode :math:`l` is the region :math:`X_l` with the discrete-time
        :class:`~ddma.core.LinearSystem` :math:`x^+ = A_l x + B_l u + c_l [+ w]` (state set
        the domain :math:`X`, input set :math:`U`, disturbance support :math:`W` when given),
        the mode of a state given by :meth:`region_of` (so boundaries go to the lowest
        region, as in :meth:`step`) and the mode Out (state stays) outside :math:`X`. Its
        ``step`` equals :meth:`step`, except that a disturbance passed to a system without
        :math:`W` is ignored there (the modes have no disturbance input) and added here."""
        from ..core import DiscreteTime, LinearSystem, PiecewiseSystem, Uncertainty

        n = self.n_x
        W = None if self.W is None else Uncertainty(support=self.W)
        systems = tuple(
            LinearSystem(
                A=self.A[l],
                B=self.B[l],
                c=self.c[l],
                state_space=self.domain,
                input_space=self.U,
                E=None if W is None else np.eye(n),
                disturbance=W,
                time=DiscreteTime(),
                name=f"region {self.names[l]}",
            )  # fmt: skip
            for l in range(self.n_regions)
        )
        return PiecewiseSystem(
            self.modes, tuple(self.regions), systems, domain=self.domain,
            mode_of=self.region_of, state_space=self.domain, name=name or "PWA system",
        )  # fmt: skip

    @property
    def n_regions(self) -> int:
        """Number of regions :math:`|L|`."""
        return len(self.regions)

    @property
    def n_x(self) -> int:
        """State dimension."""
        return self.regions[0].dim

    @property
    def n_u(self) -> int:
        """Input dimension."""
        return self.B.shape[-1]

    def region_of(self, x, tol: float = 0.0) -> np.ndarray:
        """Index of a region whose closure contains each row of ``x`` (the first one on a
        shared boundary; -1 outside the domain: mode Out of the book)."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.full(x.shape[0], -1, np.int64)
        for l, (H, k) in enumerate(self._HR):
            inside = np.all(x @ H.T <= k + tol * np.maximum(1.0, np.abs(k)), axis=1)
            out[(out < 0) & inside] = l
        return out

    def step(self, x, u, w=None) -> np.ndarray:
        """One step of the dynamics of the region of each state (Def. 6.6, ``delta_W``);
        states outside the domain stay where they are (mode Out, trivial dynamics, Sec.
        6.1). ``w``: the disturbance per row (default 0)."""
        x = np.atleast_2d(np.asarray(x, float))
        u = np.atleast_2d(np.asarray(u, float))
        l = self.region_of(x)
        out = x.copy()
        ok = l >= 0
        li = l[ok]
        out[ok] = (
            np.einsum("kij,kj->ki", self.A[li], x[ok])
            + np.einsum("kij,kj->ki", self.B[li], np.broadcast_to(u, (x.shape[0], self.n_u))[ok])
            + self.c[li]
        )
        if w is not None:
            out[ok] += np.broadcast_to(np.atleast_2d(np.asarray(w, float)), out.shape)[ok]
        return out

    def post_set(self, l: int) -> Polytope:
        """:math:`A_l X_l + c_l \\oplus W`: where region ``l`` goes without its input."""
        P = self.regions[l].affine_image(self.A[l], self.c[l])
        if self.W is not None:
            P = P.minkowski_sum(self.W)
        return P


# ----------------------------------------------------------------------------- abstraction


@dataclass
class ControlInput:
    """One abstract input of the control abstraction: at ``region``, the input region
    ``pieces`` (closed polytopes whose union is :math:`U_l^C`, or the stuttering subset
    :math:`\\hat U_l^C`), the successor regions ``successors`` (:math:`C`), the centre and
    radius of the largest Chebyshev ball of a piece (``center`` is the abstract input),
    ``stuttering`` (Def. 9.2) and ``kind``: ``"region"`` (:math:`U_l^C`) or ``"subset"``
    (Prop. 9.6, with its ``direction``)."""

    region: int
    successors: frozenset
    pieces: list
    center: np.ndarray
    radius: float
    stuttering: bool = False
    kind: str = "region"
    direction: np.ndarray | None = None


@dataclass
class PWAControlAbstraction:
    """The control transition system :math:`T_c` (`belta2017formal`, Sec. 9.1).

    ``system``: the PWA system; ``eps``: the robustness radius; ``inputs``: the abstract
    inputs kept (list of :class:`ControlInput`); ``states``: bool (|L|,), the regions kept
    (the others are blocking); ``stats``: counts of the construction (``nonempty``: input
    regions with interior; ``large``: those with radius above eps; ``kept``: after the
    blocking-state removal and Remark 9.1; ``deterministic``, ``stuttering``; ``subsets``:
    stuttering subsets added by Prop. 9.6)."""

    system: PWASystem
    eps: float
    inputs: list
    states: np.ndarray
    stats: dict = field(default_factory=dict)

    def inputs_at(self, l: int) -> list[int]:
        """Indices (into ``inputs``) of the abstract inputs available at region ``l``."""
        return [j for j, q in enumerate(self.inputs) if q.region == l]

    @property
    def guarantee(self) -> Guarantee:
        """The abstraction's property behind Prop. 9.4: from a state of a kept region,
        every concrete input within ``eps`` of an abstract input's centre leads into a
        region of its successor set (and stays in the domain)."""
        return Guarantee(
            SpecificationSatisfied("successors_in_C"),
            assumptions=_assumptions(self.system, self.eps),
            sources=(
                Citation(BOOK, "Props. 9.1-9.3, eqs. (9.4), (9.16), Alg. 17"),
                Citation(PAPER, "Sec. IV"),
            ),  # fmt: skip
            results=("R-0048",),
            status=None if self.system.W is None else "new_unproven",
            note="control transition system of a PWA system"
            + ("" if self.system.W is None else "; additive disturbance [elementary, R-0048]"),
        )

    def as_abstraction(self, system=None):
        """The record: a :class:`ddma.core.Abstraction` from ``system`` (the concrete system
        on the domain :math:`X`; default the PWA system's core record
        :meth:`PWASystem.to_system`; or another record of it, e.g. the linear system of a
        one-mode PWA system) to :math:`T_c` as a finite transition system
        (states: regions; inputs: the abstract inputs, input ``j`` enabled only at its
        region, with successors :math:`C`), related by an alternating simulation with
        :math:`T_c` on the left: region membership :math:`x \\in X_l` (functional:
        :meth:`PWASystem.region_of`), outputs the region index on both sides, and the
        interface "any input within ``eps`` (Euclidean) of the centre of input ``j``"
        (:class:`InputBall`). That every such input sends every state of :math:`X_l` into
        the regions of :math:`C` and stays in :math:`X` is (9.4) with Props. 9.1-9.3
        (`belta2017formal`); reading it as an alternating simulation
        (`tabuada2009verification`, Def. 4.19) is elementary. Nothing is recomputed."""
        from ..core import Abstraction, IndexSet, Method
        from ..core.finite_model.finite import ExplicitTransitions
        from ..core.guarantee.guarantees import RelationHolds
        from ..core.relation.relations import Equal, Relation
        from ..core.system.systems import FiniteTransitionSystem, with_output

        sysm = self.system
        if system is None:
            system = sysm.to_system()
        L, J = sysm.n_regions, len(self.inputs)
        enabled = np.zeros((L, J), bool)
        rows = [[] for _ in range(L * J)]
        for j, q in enumerate(self.inputs):
            if self.states[q.region] and q.successors:
                enabled[q.region, j] = True
                rows[q.region * J + j] = sorted(int(v) for v in q.successors)
        lens = np.array([len(r) for r in rows], np.int64)
        ptr = np.concatenate([[0], np.cumsum(lens)])
        idx = np.array([v for r in rows for v in r], np.int64)
        Q = IndexSet(L)
        abstract = FiniteTransitionSystem(
            ExplicitTransitions(enabled, ptr, idx), output_space=Q,
            output_map=_identity_index, time=system.time, name="T_c",
        )  # fmt: skip
        X = as_polytope(system.state_space)
        if not all(X.contains_set(R) for R in sysm.regions):
            raise ValueError("the system's state space must contain every region")
        # T_c is on the left and starts in every region, so each region needs a related
        # concrete initial state (Def. 4.19, condition 1): the concrete initial set is the
        # whole domain X (an interior point of X_l is related to l), stated explicitly
        # because the entry's own X0 may be smaller [elementary]
        concrete = with_output(
            _with_initial(system, system.state_space), Q, RegionMembership(sysm).abstract_state
        )
        rel = Relation(
            "alternating_simulation",
            "abstract",
            Equal(),
            witness=RegionMembership(sysm),
            interface=InputBall(np.array([q.center for q in self.inputs]), self.eps),
        )
        g = Guarantee(
            RelationHolds(rel),
            # the relation needs no boundary assumption: on a boundary the plant's mode is
            # region_of's region, and robust inputs never reach a region outside C
            assumptions=tuple(a for a in _assumptions(sysm, self.eps) if a.name != "boundaries"),
            sources=(
                Citation(BOOK, "Props. 9.1-9.3, eqs. (9.4), (9.16), Alg. 17"),
                Citation(PAPER, "Sec. IV"),
                Citation("tabuada2009verification", "Def. 4.19"),
            ),
            results=("R-0048",),
            status=None if sysm.W is None else "new_unproven",
            note="(9.4) read as an alternating simulation with region outputs [elementary]; "
            "on a region boundary the plant takes region_of's mode"
            + ("" if sysm.W is None else "; additive disturbance [elementary, R-0048]"),
        )
        method = Method(
            "ddma.pwa_control",
            (Citation(BOOK, "Alg. 17"), Citation(PAPER, "Sec. IV")),
            {"eps": float(self.eps), "n_regions": int(L), "n_inputs": int(J)},
        )
        return Abstraction(concrete, abstract, rel, (g,), method)


def _with_initial(system, initial):
    """``system`` (a dataclass record of ``ddma.core``) with initial set ``initial``. Raises
    TypeError for another system: the record needs this initial set to hold."""
    import dataclasses

    if dataclasses.is_dataclass(system) and any(
        f.name == "initial" for f in dataclasses.fields(system)
    ):
        return dataclasses.replace(system, initial=initial)
    raise TypeError("the PWA record needs a ddma.core system record with an initial set")


def _identity_index(q):
    """Output of a region state of :math:`T_c`: its index."""
    return q


@dataclass(frozen=True, eq=False)
class RegionMembership:
    """:math:`R = \\{(x, l) : l = \\mathrm{region\\_of}(x)\\}`: a state and the region
    :meth:`PWASystem.region_of` gives it (the first region whose closure contains it, so a
    point on a shared boundary is related to one region only)."""

    system: PWASystem
    name: str = field(default="region_membership", init=False)

    def abstract_state(self, x_c):
        """The region of each row of ``x_c`` (an int for one point); ValueError outside
        the domain."""
        x = np.asarray(x_c, float)
        l = self.system.region_of(np.atleast_2d(x))
        if np.any(l < 0):
            raise ValueError("some points lie outside the regions")
        return int(l[0]) if x.ndim <= 1 else l

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` lies in the domain and its region is ``x_a``."""
        l = self.system.region_of(np.atleast_2d(np.asarray(x_c, float)))
        return bool(np.all(l >= 0) and np.all(l == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_regions": self.system.n_regions}


@dataclass(frozen=True, eq=False)
class EuclideanBall:
    """The closed ball of radius ``radius`` around ``center`` (Euclidean norm)."""

    center: np.ndarray
    radius: float

    @property
    def dim(self) -> int:
        """Dimension."""
        return int(np.size(self.center))

    def contains(self, u) -> np.ndarray:
        """Whether each row of ``u`` lies in the ball."""
        u = np.atleast_2d(np.asarray(u, float))
        return np.linalg.norm(u - np.asarray(self.center, float), axis=1) <= self.radius

    def support(self, D) -> np.ndarray:
        """Support function :math:`h(d) = d^\\top c + r \\|d\\|_2` for each row of ``D``
        [elementary: Cauchy-Schwarz]."""
        D = np.atleast_2d(np.asarray(D, float))
        return D @ np.asarray(self.center, float) + self.radius * np.linalg.norm(D, axis=1)

    def box_hull(self) -> Box:
        """The smallest box that contains the ball."""
        c = np.asarray(self.center, float)
        return Box(c - self.radius, c + self.radius)

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` points, uniformly distributed over the ball."""
        d = rng.standard_normal((int(n), self.dim))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        r = self.radius * rng.random((int(n), 1)) ** (1.0 / self.dim)
        return np.asarray(self.center, float) + r * d

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "ball", "center": np.asarray(self.center).tolist(),
                "radius": float(self.radius)}  # fmt: skip


@dataclass(frozen=True, eq=False)
class InputBall:
    """Abstract input ``j`` of :math:`T_c` is answered by any concrete input within ``eps``
    (Euclidean) of its centre ``centers[j]`` (`belta2017formal`, (9.4)): the answer is the
    :class:`EuclideanBall`."""

    centers: np.ndarray
    eps: float
    name: str = field(default="input_ball", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The ball of input ``u_a``."""
        return EuclideanBall(np.asarray(self.centers[int(u_a)], float), float(self.eps))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "n_inputs": int(len(self.centers)),
                "eps": float(self.eps)}  # fmt: skip


def _assumptions(sysm: PWASystem, eps: float) -> tuple:
    out = [
        Assumption(
            "pwa_model",
            "the concrete system is the given piecewise-affine system (exact model)",
            certified=False,
        ),
        Assumption(
            "boundaries",
            "no state of a closed-loop trajectory lies on a boundary between regions (the "
            "book's standing assumption, Sec. 6.3: measure-zero sets are ignored)",
            certified=False,
        ),
        Assumption(
            "input_perturbation",
            f"applied inputs lie within distance {eps:g} (Euclidean) of the abstract input",
        ),
        Assumption(
            "rounding",
            "floating-point linear programs and hulls (SciPy HiGHS, Qhull) are not certified",
            certified=False,
        ),
    ]
    return tuple(out)


def _tol(P: Polytope) -> float:
    return 1e-9 * max(1.0, float(np.abs(P.k).max()) if P.k.size else 1.0)


def _radius(P: Polytope):
    """Chebyshev ball of ``P``; radius 0 when it is empty or the LP fails (a piece is then
    dropped, which only removes inputs: sound)."""
    if P.is_empty():
        return None, 0.0
    try:
        return P.chebyshev_ball()
    except (TypeError, ValueError, RuntimeError):  # LP without a solution (numerical trouble)
        return None, 0.0


def _split(sig: Polytope, targets: dict, rmin: float) -> list[tuple[Polytope, frozenset]]:
    """Split ``sig`` along each set of ``targets`` (region -> input polytope); return the
    pieces with interior (Chebyshev radius above ``rmin``) and the set of regions whose
    target contains each piece. Input dimension 1 or 2: exact clipping of vertex lists
    (:func:`_split_low`); otherwise linear programs on the polytopes."""
    if sig.dim <= 2:
        return _split_low(sig, targets, rmin)
    pieces = [(sig, frozenset())]
    for lp, S in targets.items():
        nxt = []
        for P, C in pieces:
            inter = P.intersection(S)
            if _radius(inter)[1] > rmin:
                nxt.append((inter, C | {lp}))
            for D in P.difference(S):
                if _radius(D)[1] > rmin:
                    nxt.append((D, C))
        pieces = nxt
    return pieces


# --- convex polygons (input dimension 1 or 2) as vertex lists ------------------------------


def _verts(P: Polytope) -> np.ndarray | None:
    """Vertices of a bounded polytope of dimension 1 (as [min, max]) or 2 (counter-
    clockwise); ``None`` when empty."""
    if P.is_empty():
        return None
    V = P.vertices()
    if P.dim == 1:
        return np.array([[V.min()], [V.max()]])
    if V.shape[0] < 3:
        return V
    c = V.mean(0)
    order = np.argsort(np.arctan2(V[:, 1] - c[1], V[:, 0] - c[0]))
    return V[order]


def _clip(V, h, k):
    """``V`` (vertex list) cut by the half-space :math:`h^\\top u \\le k` (Sutherland-
    Hodgman in the plane); ``None`` when nothing is left."""
    if V is None:
        return None
    h = np.asarray(h, float).reshape(-1)
    if V.shape[1] == 1:
        a, b = float(V[0, 0]), float(V[1, 0])
        if h[0] > 0:
            b = min(b, k / h[0])
        elif h[0] < 0:
            a = max(a, k / h[0])
        elif k < 0:
            return None
        return None if a > b else np.array([[a], [b]])
    d = V @ h - k
    out = []
    n = V.shape[0]
    for i in range(n):
        p, q, dp, dq = V[i], V[(i + 1) % n], d[i], d[(i + 1) % n]
        if dp <= 0:
            out.append(p)
        if (dp < 0 < dq) or (dq < 0 < dp):
            out.append(p + (q - p) * (dp / (dp - dq)))
    return np.array(out) if len(out) >= 3 else None


def _r_upper(V) -> float:
    """Upper bound of the inradius: half the length (1-D); in 2-D the smaller of 2 area /
    perimeter (for a convex set the area is at least inradius x perimeter / 2) and
    perimeter / (2 pi)."""
    if V is None:
        return 0.0
    if V.shape[1] == 1:
        return 0.5 * float(V[1, 0] - V[0, 0])
    W = V - V.mean(0)  # centred: the shoelace sum loses less to rounding
    x, y = W[:, 0], W[:, 1]
    area = 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))
    per = float(np.linalg.norm(W - np.roll(W, -1, axis=0), axis=1).sum())
    # a convex set's inradius is also at most perimeter / (2 pi) (the disc is the extreme
    # case); this bound keeps rounding in the area of a tiny polygon from passing
    return min(2 * area / per, per / (2 * np.pi)) if per > 0 else 0.0


def _to_polytope(V) -> Polytope:
    """The polytope of a vertex list (1-D interval or counter-clockwise polygon)."""
    if V.shape[1] == 1:
        P = Polytope([[1.0], [-1.0]], [V[1, 0], -V[0, 0]])
    else:
        x, y = V[:, 0], V[:, 1]
        if float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) < 0:
            V = V[::-1]
        E = np.roll(V, -1, axis=0) - V
        keep = np.linalg.norm(E, axis=1) > 1e-12 * max(1.0, float(np.abs(V).max()))
        N = np.stack([E[:, 1], -E[:, 0]], 1)[keep]
        P = Polytope(N, np.einsum("ij,ij->i", N, V[keep]))
        V = V[keep]
    P._vertices = np.array(V, float)  # known: skip vertex enumeration
    P._vertices.setflags(write=False)
    P._empty, P._bounded = False, True
    return P


def _split_low(sig: Polytope, targets: dict, rmin: float):
    pieces = [(_verts(sig), frozenset())]
    for lp, S in targets.items():
        rows = list(zip(S.H, S.k))
        rows += list(zip(S.H_eq, S.k_eq)) + list(zip(-S.H_eq, -S.k_eq))  # equalities
        nxt = []
        for V, C in pieces:
            inter = V
            for h, k in rows:
                inter = _clip(inter, h, k)
            if _r_upper(inter) > rmin:
                nxt.append((inter, C | {lp}))
            for j, (hj, kj) in enumerate(rows):  # pieces of V minus S (Polytope.difference)
                D = _clip(V, -hj, -kj)
                for h, k in rows[:j]:
                    D = _clip(D, h, k)
                if _r_upper(D) > rmin:
                    nxt.append((D, C))
        pieces = nxt
    out = []
    for V, C in pieces:
        P = _to_polytope(V)
        if P.H.shape[0] > V.shape[1]:  # at least n + 1 rows: bounded with interior
            out.append((P, C))
    return out


def _stutter_margin(sysm: PWASystem, l: int, vu: np.ndarray):
    """Separating-hyperplane LP of Prop. 9.5: max t s.t. a^T z >= t for all points z of
    (A - I) V(X_l) + c + B V(U) [+ V(W)], -1 <= a <= 1. Returns (t, a)."""
    from scipy.optimize import linprog

    n = sysm.n_x
    vx = sysm.regions[l].vertices()
    Z = (vx @ (sysm.A[l] - np.eye(n)).T + sysm.c[l])[:, None, :] + (vu @ sysm.B[l].T)[None]
    Z = Z.reshape(-1, n)
    if sysm.W is not None:
        Z = (Z[:, None, :] + sysm.W.vertices()[None]).reshape(-1, n)
    Z = np.unique(np.round(Z, 14), axis=0)
    # variables (a, t): minimize -t; -a^T z + t <= 0
    A_ub = np.hstack([-Z, np.ones((Z.shape[0], 1))])
    res = linprog(
        np.append(np.zeros(n), -1.0),
        A_ub=A_ub,
        b_ub=np.zeros(Z.shape[0]),
        bounds=[(-1, 1)] * n + [(None, None)],
        method="highs",
    )
    if res.status != 0:
        return -np.inf, np.zeros(n)
    a = res.x[:n]
    return float((Z @ a).min()), a  # the margin re-checked on all points, not the LP's t


def _directions(n: int, count: int, seed: int) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, n))
    if n == 1:
        return np.array([[1.0], [-1.0]])
    if n == 2:
        th = 2 * np.pi * np.arange(count) / count
        return np.stack([np.cos(th), np.sin(th)], 1)
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((count, n))
    return D / np.linalg.norm(D, axis=1, keepdims=True)


def _stutter_subset(sysm: PWASystem, l: int, pieces: list, a: np.ndarray, delta: float):
    """Prop. 9.6 for direction ``a``: the pieces cut by a^T B u >= delta - min over the
    vertices of a^T((A - I) v + c [+ w]). Returns (pieces, centre, radius)."""
    n = sysm.n_x
    vx = sysm.regions[l].vertices()
    base = vx @ (sysm.A[l] - np.eye(n)).T @ a + sysm.c[l] @ a
    low = float(base.min())
    if sysm.W is not None:
        low += float((sysm.W.vertices() @ a).min())
    h = -(a @ sysm.B[l])
    if not np.any(h):
        return ([], None, 0.0) if low < delta else (pieces, None, None)
    half = Polytope(h[None, :], [low - delta])
    best = (None, 0.0)
    cut = []
    for P in pieces:
        if P.dim <= 2:
            V = _clip(_verts(P), h, low - delta)
            if _r_upper(V) <= 0:
                continue  # no interior left
            Q = _to_polytope(V)
            if _r_upper(V) <= best[1]:  # cannot beat the best piece: keep it, skip the LP
                cut.append(Q)
                continue
        else:
            Q = P.intersection(half)
        cc, r = _radius(Q)
        if r > 0:
            cut.append(Q if P.dim <= 2 else Q.minimal())
            if r > best[1]:
                best = (cc, r)
    return cut, best[0], best[1]


def control_abstraction(
    system: PWASystem,
    eps: float,
    *,
    stuttering: bool = True,
    reduce: bool = True,
    n_directions: int = 32,
    seed: int = 0,
) -> PWAControlAbstraction:
    """Build the control transition system :math:`T_c` of ``system`` with robustness
    ``eps`` (`belta2017formal`, Alg. 17; see the module docstring). ``stuttering``: mark
    stuttering inputs (Prop. 9.5) and add stuttering subsets (Prop. 9.6, ``n_directions``
    candidate directions plus one from an LP; ``seed`` for the random directions above two
    dimensions). ``reduce``: drop dominated inputs (Remark 9.1)."""
    if eps < 0:
        raise ValueError("eps must be non-negative")
    sysm = system
    L = sysm.n_regions
    rmin = max(1e-9 * max(1.0, float(np.abs(sysm.U.vertices()).max())), 0.0)
    stats = {"nonempty": 0, "large": 0, "stuttering_regions": 0, "subsets": 0}
    # The text asks for a radius above eps. Regular thresholds give many radii equal to eps, and
    # rounding would decide about each of them; leaving them all out only removes inputs (sound).
    limit = eps * (1 + 1e-9)
    cand: list[ControlInput] = []
    boxes = [R.box_hull() for R in sysm.regions]
    neg_post = {}
    for l in range(L):
        neg_post[l] = sysm.post_set(l)
    for l in range(L):
        P = neg_post[l]
        sig = sysm.domain.pontryagin_difference(P).affine_preimage(sysm.B[l]).intersection(sysm.U)
        if _radius(sig)[1] <= rmin:
            continue
        sig = sig.minimal()
        targets = {}
        Pm = P.reflect()
        # box pre-filter: regions that the box hull of A X_l + c + W + B Sigma^l misses
        reach = P.minkowski_sum(sig.affine_image(sysm.B[l])).box_hull()
        for lp in range(L):
            bh = boxes[lp]
            if np.any(bh.lo > reach.hi + rmin) or np.any(bh.hi < reach.lo - rmin):
                continue
            T = sysm.regions[lp].minkowski_sum(Pm).affine_preimage(sysm.B[l]).intersection(sig)
            # every non-empty target splits (also a thin one: the pieces outside it are
            # closed sets beyond its rows, so their robust inputs avoid it; R-0048 step 1)
            if not T.is_empty():
                try:
                    targets[lp] = T.minimal()
                except (TypeError, ValueError, RuntimeError):  # trouble: keep the raw rows
                    targets[lp] = T
        groups: dict = {}
        for piece, C in _split(sig, targets, rmin):
            if not C:
                continue  # a sliver left by rounding: every input of sig lands in X
            groups.setdefault(C, []).append(piece)
        for C, pieces in groups.items():
            stats["nonempty"] += 1
            balls = [_radius(p) for p in pieces]
            i = int(np.argmax([r for _, r in balls]))
            center, r = balls[i]
            if r <= limit:  # equal to eps up to rounding: not larger
                continue
            stats["large"] += 1
            q = ControlInput(l, C, pieces, np.asarray(center, float), float(r))
            cand.append(q)
            if not stuttering or l not in C:
                continue
            vu = np.vstack([p.vertices() for p in pieces])
            t, _ = _stutter_margin(sysm, l, vu)
            scale = max(1.0, float(np.abs(sysm.regions[l].vertices()).max()))
            if t > 1e-9 * scale:
                q.stuttering = True
                stats["stuttering_regions"] += 1
                continue
            # Prop. 9.6: best stuttering subset over candidate directions
            dirs = list(_directions(sysm.n_x, n_directions, seed + l))
            _, a0 = _stutter_margin(sysm, l, q.center[None, :])
            if np.linalg.norm(a0) > 0:
                dirs.append(a0 / np.linalg.norm(a0))
            delta = 1e-9 * scale
            best = None
            for a in dirs:
                cut, cc, rr = _stutter_subset(sysm, l, pieces, np.asarray(a, float), delta)
                if rr is None:  # the direction does not depend on u and always separates
                    cut, cc, rr = pieces, q.center, q.radius
                if rr > limit and (best is None or rr > best[2]):
                    best = (cut, cc, rr, np.asarray(a, float))
            if best is not None:
                stats["subsets"] += 1
                cand.append(ControlInput(l, C, best[0], np.asarray(best[1], float),
                                         float(best[2]), True, "subset", best[3]))  # fmt: skip
    # Alg. 17 line 13: remove blocking regions with the inputs that may lead into them
    alive = np.zeros(L, bool)
    for q in cand:
        alive[q.region] = True
    while True:
        keep = [q for q in cand if alive[q.region] and all(alive[s] for s in q.successors)]
        alive_new = np.zeros(L, bool)
        for q in keep:
            alive_new[q.region] = True
        cand = keep
        if np.array_equal(alive_new, alive):
            break
        alive = alive_new
    if reduce:  # Remark 9.1, within each kind (stuttering / not)
        kept = []
        for q in cand:
            dominated = any(
                o is not q
                and o.region == q.region
                and o.stuttering == q.stuttering
                and (o.successors < q.successors or (o.successors == q.successors and
                                                     (o.radius, id(o)) > (q.radius, id(q))))
                for o in cand
            )  # fmt: skip
            if not dominated:
                kept.append(q)
        cand = kept
    stats["kept"] = len(cand)
    stats["deterministic"] = sum(len(q.successors) == 1 for q in cand)
    stats["stuttering"] = sum(q.stuttering for q in cand)
    stats["regions_kept"] = int(alive.sum())
    return PWAControlAbstraction(sysm, float(eps), cand, alive, stats)


# ----------------------------------------------------------------------------- synthesis


@dataclass
class PWAController:
    """A feedback control strategy for the PWA system (`belta2017formal`, Def. 9.1) from
    :func:`synthesize`.

    ``winning``: bool (|L|,), regions from which the specification is guaranteed with the
    automaton's initial state. Use :meth:`start` and :meth:`input` to run it, or
    :meth:`simulate`. ``abstraction``, ``automaton``, ``propositions`` (name -> set of
    region indices) and ``solution`` (the game) are kept for inspection."""

    abstraction: PWAControlAbstraction
    automaton: Automaton
    propositions: dict
    winning: np.ndarray
    solution: GameSolution
    stuttering: bool
    _ctrl: dict = field(repr=False, default_factory=dict)
    _choice: dict = field(repr=False, default_factory=dict)

    def letter(self, l: int) -> frozenset:
        """The valuation of the automaton's propositions at region ``l``."""
        return frozenset(a for a, S in self.propositions.items() if l in S)

    def start(self):
        """The controller's initial memory: (automaton state, previous region, previous
        input)."""
        return (int(self.automaton.initial[0][0]), -1, -1)

    def input(self, memory, x):
        """``(j, u, memory')`` at state ``x``: the abstract input index ``j`` (into
        ``abstraction.inputs``), its centre ``u`` and the next memory. Raises
        ``RuntimeError`` outside the winning region of the current memory."""
        s, pl, pj = memory
        l = int(self.abstraction.system.region_of(x)[0])
        if l < 0:
            raise RuntimeError("the state left the domain")
        key = (l, s, pj) if (self.stuttering and pl == l and pj >= 0 and
                             self.abstraction.inputs[pj].stuttering) else (l, s, -1)  # fmt: skip
        if key not in self._choice:
            raise RuntimeError("no winning input at this state and memory")
        j = self._choice[key]
        es = self.automaton.step(s, self.letter(l))
        s2 = int(es[0].dst[0])
        return j, self.abstraction.inputs[j].center.copy(), (s2, l, j)

    def simulate(self, x0, steps: int, rng=None, noise: bool = True, w=None):
        """Closed-loop trajectory from ``x0`` for ``steps`` steps: states (steps+1, n),
        regions (steps+1,), inputs (steps, m). With ``noise`` the applied input is the
        abstract input plus a uniform perturbation in the open ball of radius ``eps`` (as in
        the book's simulations); ``w``: callable k -> disturbance (default 0)."""
        rng = np.random.default_rng(rng)
        sysm = self.abstraction.system
        eps = self.abstraction.eps
        x = np.asarray(x0, float).reshape(1, -1)
        mem = self.start()
        X, R, U = [x[0].copy()], [int(sysm.region_of(x)[0])], []
        for k in range(steps):
            _, u, mem = self.input(mem, x[0])
            if noise and eps > 0:
                d = rng.standard_normal(u.size)
                d *= eps * 0.999 * rng.random() ** (1 / u.size) / np.linalg.norm(d)
                u = u + d
            x = sysm.step(x, u, None if w is None else w(k))
            X.append(x[0].copy())
            R.append(int(sysm.region_of(x)[0]))
            U.append(u)
        return np.array(X), np.array(R), np.array(U)

    @property
    def guarantee(self) -> Guarantee:
        """Prop. 9.4: the closed loop satisfies the automaton's specification from every
        state of a winning region; ``new_unproven`` with stuttering (ddma's margin and
        game encoding: new, reviewed (R-0049)) or a disturbance [elementary, R-0048]."""
        used = self.stuttering and any(q.stuttering for q in self.abstraction.inputs)
        new = used or self.abstraction.system.W is not None
        return Guarantee(
            SpecificationSatisfied("automaton"),
            sources=(
                Citation(BOOK, "Def. 9.1, Prop. 9.4, Sec. 9.3"),
                Citation(PAPER, "Sec. V-VI"),
            ),  # fmt: skip
            depends_on=(self.abstraction.guarantee,),
            results=("R-0048", "R-0049") if used else ("R-0048",),
            status="new_unproven" if new else None,
            note="LTL control of a PWA system through its control transition system"
            + (
                "; stuttering through the Fin(change) game encoding, new, reviewed (R-0049)"
                if used
                else ""
            ),
        )


def _or(a: Acceptance, b: Acceptance) -> Acceptance:
    return Acceptance("or", (a, b))


def synthesize(
    abstraction: PWAControlAbstraction,
    automaton: Automaton,
    propositions: dict,
    *,
    stuttering: bool = True,
    backend: str = "auto",
) -> PWAController:
    """Solve the LTL (automaton) control problem on the control abstraction (Sec. 9.2,
    with stuttering inputs as in Sec. 9.3 when ``stuttering``; see the module docstring
    for ddma's game encoding). ``automaton``: deterministic, any Emerson-Lei acceptance
    that allows positional strategies (Rabin, Büchi, co-Büchi, parity); ``propositions``:
    name -> iterable of region indices (each proposition of the automaton must be given).
    """
    if not automaton.is_deterministic():
        raise ValueError("the automaton must be deterministic")
    props = {a: frozenset(int(i) for i in v) for a, v in propositions.items()}
    missing = [a for a in automaton.aps if a not in props]
    if missing:
        raise ValueError(f"no region set for proposition(s) {missing}")
    abst = abstraction
    L = abst.system.n_regions
    S = automaton.n_states
    ins = abst.inputs
    stut = [stuttering and q.stuttering for q in ins]
    CH = automaton.n_sets  # the 'change' colour
    # vertices
    vid: dict = {}

    def vertex(key, owner):
        if key not in vid:
            vid[key] = (len(vid), owner)
        return vid[key][0]

    src, dst, col = [], [], []
    by_region = {l: abst.inputs_at(l) for l in range(L) if abst.states[l]}
    step_cache = {}

    def aut_step(s, l):
        k = (s, l)
        if k not in step_cache:
            es = automaton.step(s, frozenset(a for a in automaton.aps if l in props[a]))
            step_cache[k] = (int(es[0].dst[0]), sum(1 << i for i in es[0].acc)) if es else None
        return step_cache[k]

    blocked = vertex(("blocked",), 0)
    todo = [("c", l, s, -1) for l in by_region for s in range(S)]
    seen = set()
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        _, l, s, pj = key
        v = vertex(key, 0)
        nxt = aut_step(s, l)
        for j in by_region[l]:
            if nxt is None:
                src.append(v)
                dst.append(blocked)
                col.append(0)
                continue
            s2, bits = nxt
            ch = 0 if (pj == j and stut[j]) else (1 << CH)
            e = vertex(("e", l, s2, j), 1)
            src.append(v)
            dst.append(e)
            col.append(bits | (ch if stuttering else 0))
            ekey = ("e", l, s2, j)
            if ekey in seen:
                continue
            seen.add(ekey)
            for lp in sorted(ins[j].successors):
                if lp == l and stut[j]:
                    t = ("c", l, s2, j)
                else:
                    t = ("c", lp, s2, -1)
                src.append(e)
                dst.append(vertex(t, 0))
                col.append(0)
                todo.append(t)
    owner = np.zeros(len(vid), np.int8)
    for _, (i, o) in vid.items():
        owner[i] = o
    arena = Arena(owner, np.array(src, np.int64), np.array(dst, np.int64),
                  np.array(col, np.uint64))  # fmt: skip
    acc = automaton.acceptance
    if stuttering:
        acc = _or(acc, Acceptance("Fin", set=CH))
    sol = solve_emerson_lei(arena, acc, backend=backend)
    if sol.strategy is None:
        raise ValueError("the acceptance condition needs memory beyond the automaton")
    s0 = int(automaton.initial[0][0])
    win = np.zeros(L, bool)
    choice = {}
    inv = {i: key for key, (i, _) in vid.items()}
    for key, (i, _owner) in vid.items():
        if key[0] != "c":
            continue
        _, l, s, pj = key
        if sol.win0[i]:
            e = int(sol.strategy[i])
            if e >= 0 and dst[e] != blocked:
                choice[(l, s, pj)] = inv[dst[e]][3]
            if s == s0 and pj == -1:
                win[l] = True
    return PWAController(abst, automaton, props, win, sol, stuttering, {}, choice)
