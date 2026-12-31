"""Finite-horizon control of reaction-diffusion equations (Le Coënt and Fribourg 2020).

Catalogue #268 (wave 13). A reaction-diffusion equation :math:`\\partial_t y = \\sigma \\Delta y +
f(y)` whose boundary values are switched between finitely many levels is discretised in space.
The resulting differential equation (`lecoent2020guaranteed` Sec. 2.1)

.. math:: \\dot y = A y + B u + f(y), \\qquad y \\in S = [a, b]^M,\\ u \\in U \\text{ (finite)},

has a symmetric :math:`A`, :math:`f` acts on each entry alone, and for enough diffusion the
one-sided Lipschitz constant :math:`\\lambda = \\lambda_{\\max}(A) + \\sup f'` is negative: all
solutions approach each other at the rate :math:`|\\lambda|`. The source plans on a grid of
:math:`S` with the explicit Euler scheme and dynamic programming, on a coarse space grid, and
applies the plan to a finer one.

What is here (theory register R-0165)
-------------------------------------

- :class:`DiffusionSystem`, :func:`reaction_diffusion`: the space-discretised system, its
  constants and proven bounds of the error of the Euler scheme (items 1, 2).
- :class:`HorizonPlanner`: the source's procedure :math:`PROC_k^\\varepsilon` (Defs. 1-3), with
  an error after :math:`j` periods, :math:`e_{j+1} = e^{\\lambda \\tau} e_j + \\rho +
  \\varepsilon`, that uses the decay :math:`\\lambda` (item 3).
- :class:`SpaceReduction`: a coarse and a fine space grid. Theorem 3 of the source, the error
  bound of this step, is **false as stated** (item 4); this class has a corrected bound (item 5).
- :func:`certify_plan`: what a plan achieves on a system of any size, for all initial
  states of the cube in a ball, from one simulation (item 6).

Scope: the guarantees are about the space-discretised equation, as in the source. The distance to
the partial differential equation itself is not bounded, here or there.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from ..core import Box, Citation, FiniteSet, Guarantee
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, ErrorBound, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation, SameInput
from ..core.system.statespace import ContinuousTimeSystem

__all__ = [
    "Reaction",
    "bistable_reaction",
    "DiffusionSystem",
    "reaction_diffusion",
    "source_euler_error",
    "source_substep_limit",
    "HorizonPlanner",
    "HorizonPlan",
    "PlanCertificate",
    "certify_plan",
    "ProjectionBall",
    "SpaceReduction",
    "pair_average",
    "interpolation",
]

SOURCE = "lecoent2020guaranteed"
RESULT = "R-0165"


@dataclass(frozen=True)
class Reaction:
    """The reaction term :math:`f`, applied to each entry of the state.

    ``f``: a vectorised function; ``slope``: bounds :math:`(\\inf f', \\sup f')` and
    ``curvature``: a bound on :math:`|f''|`, all on the range of values :math:`[a, b]` of the
    system that uses it. The bounds are the caller's claim (they are not checked)."""

    f: Callable
    slope: tuple
    curvature: float
    name: str = ""

    def __post_init__(self):
        lo, hi = (float(v) for v in self.slope)
        if not (np.isfinite([lo, hi]).all() and lo <= hi):
            raise ValueError("slope must be a finite pair (inf f', sup f')")
        if not (np.isfinite(self.curvature) and self.curvature >= 0):
            raise ValueError("curvature must be a finite bound on |f''|")
        object.__setattr__(self, "slope", (lo, hi))
        object.__setattr__(self, "curvature", float(self.curvature))


def bistable_reaction(theta: float) -> Reaction:
    """:math:`f(y) = y (1 - y)(y - \\theta)` on :math:`[0, 1]`, :math:`0 < \\theta < 1`, with the
    exact bounds of its derivatives (Example 1 of the source: :math:`\\theta = 0.3`)."""
    th = float(theta)
    if not 0 < th < 1:
        raise ValueError("theta must lie in (0, 1)")
    s = 1 + th  # f = -y^3 + s y^2 - th y, f' = -3 y^2 + 2 s y - th, f'' = 2 s - 6 y
    return Reaction(
        lambda y: y * (1 - y) * (y - th),
        (min(-th, th - 1), s * s / 3 - th),  # f'(0), f'(1); the maximum is at y = s / 3
        max(2 * s, 6 - 2 * s),
        f"bistable({th:g})",
    )


@dataclass(frozen=True, eq=False)
class DiffusionSystem:
    """:math:`\\dot y = A y + B u + f(y)` on the cube :math:`S = [a, b]^M` with inputs in a finite
    set.

    ``A`` (M, M): symmetric, with non-negative entries off the diagonal; ``B`` (M, k);
    ``inputs`` (m, k): one row per mode; ``values`` :math:`(a, b)`. The constructor checks that the
    vector field points into the cube on its faces for every input, so no solution leaves it (up
    to a relative tolerance of 1e-9 for rounding). :func:`reaction_diffusion` builds the
    one-dimensional case; a grid on another domain only needs its own ``A`` and ``B``."""

    A: np.ndarray
    B: np.ndarray
    reaction: Reaction
    inputs: np.ndarray
    values: tuple = (0.0, 1.0)
    name: str = ""

    def __post_init__(self):
        A = np.atleast_2d(np.array(self.A, float))
        B = np.atleast_2d(np.array(self.B, float))
        U = np.atleast_2d(np.array(self.inputs, float))
        a, b = (float(v) for v in self.values)
        M = len(A)
        if A.shape != (M, M) or B.shape[0] != M or U.shape[1] != B.shape[1]:
            raise ValueError("A must be (M, M), B (M, k) and inputs (m, k)")
        if not a < b:
            raise ValueError("values must be an interval (a, b) with a < b")
        if not np.array_equal(A, A.T):
            raise ValueError("A must be symmetric")
        if np.any(A[~np.eye(M, dtype=bool)] < 0):
            raise ValueError("the entries of A off the diagonal must be >= 0")
        for M_ in (A, B, U):
            M_.setflags(write=False)
        for k, v in dict(A=A, B=B, inputs=U, values=(a, b)).items():
            object.__setattr__(self, k, v)
        drive, f = U @ B.T, self.reaction.f
        row = A.sum(axis=1)
        tol = 1e-9 * (1 + np.abs(A).max() * max(abs(a), abs(b)) + np.abs(drive).max())
        if np.any(a * row + drive + f(a) < -tol) or np.any(b * row + drive + f(b) > tol):
            raise ValueError("the vector field leaves the cube [a, b]^M for some input")
        eig = np.linalg.eigvalsh(A)
        s_lo, s_hi = self.reaction.slope
        object.__setattr__(self, "_drive", drive)
        object.__setattr__(self, "_osl", float(eig[-1] + s_hi))
        object.__setattr__(self, "_lip", float(max(abs(eig[0] + s_lo), abs(eig[-1] + s_hi))))

    @property
    def size(self) -> int:
        """Number of space points :math:`M`."""
        return len(self.A)

    @property
    def n_modes(self) -> int:
        """Number of modes (rows of ``inputs``)."""
        return len(self.inputs)

    @property
    def domain(self) -> Box:
        """The cube :math:`S`."""
        return Box(np.full(self.size, self.values[0]), np.full(self.size, self.values[1]))

    @property
    def one_sided_lipschitz(self) -> float:
        """:math:`\\lambda = \\lambda_{\\max}(A) + \\sup f'` (proof of Prop. 2 of the source): two
        solutions in the cube with the same input satisfy :math:`\\|y(t) - y'(t)\\| \\le
        e^{\\lambda t} \\|y(0) - y'(0)\\|` in the Euclidean norm."""
        return self._osl

    @property
    def lipschitz(self) -> float:
        """A Lipschitz constant of the vector field: the largest absolute value of an eigenvalue
        that :math:`A + \\operatorname{diag}(f')` can have."""
        return self._lip

    @property
    def speed(self) -> float:
        """A bound on :math:`\\|A y + B u + f(y)\\|` over :math:`S` and all inputs (entry by
        entry)."""
        a, b = self.values
        f, d = self.reaction.f, np.diag(self.A)
        off = self.A.sum(axis=1) - d
        up = np.maximum(d + self.reaction.slope[1], 0) * (b - a)  # 0 if the entry's own part falls
        hi = off * b + self._drive.max(axis=0) + d * a + f(a) + up
        lo = off * a + self._drive.min(axis=0) + d * b + f(b) - up
        return float(np.linalg.norm(np.maximum(np.abs(hi), np.abs(lo))))

    def vector_field(self, y, mode) -> np.ndarray:
        """:math:`A y + B u + f(y)` for rows ``y`` and the input of number ``mode`` (one, or one
        per row)."""
        y = np.asarray(y, float)
        return y @ self.A + self._drive[mode] + self.reaction.f(y)

    def system(self) -> ContinuousTimeSystem:
        """The system as a core record; its input is a row of ``inputs``."""
        A, B, f = self.A, self.B, self.reaction.f
        return ContinuousTimeSystem(
            lambda y, u, w: y @ A + u @ B.T + f(y),
            self.domain,
            FiniteSet(self.inputs),
            name=self.name or "reaction_diffusion",
        )

    # ------------------------------------------------------------------ Euler scheme
    def max_step(self) -> float:
        """The largest Euler step for which the scheme keeps the cube invariant: every entry of
        :math:`I + \\Delta t (A + \\operatorname{diag}(f'))` is non-negative (R-0165, item 2)."""
        d = -(np.diag(self.A).min() + self.reaction.slope[0])
        return float("inf") if d <= 0 else float(1 / d)

    def _dt(self, tau, substeps) -> float:
        n = int(substeps)
        if n < 1 or not tau > 0:
            raise ValueError("tau must be positive and substeps >= 1")
        dt = float(tau) / n
        if dt > self.max_step() * (1 + 1e-9):  # the margin is for the rounding of the quotient
            raise ValueError(
                f"step {dt:.3g} above {self.max_step():.3g}, where the Euler scheme may leave "
                f"the cube; use at least {int(np.ceil(tau / self.max_step()))} substeps"
            )
        return dt

    def euler(self, y, mode, tau: float, substeps: int) -> np.ndarray:
        """The Euler scheme from rows ``y`` over the time ``tau`` with one mode."""
        dt = self._dt(tau, substeps)
        y = np.array(np.atleast_2d(np.asarray(y, float)))
        step, drive, f = np.eye(self.size) + dt * self.A, dt * self._drive[mode], self.reaction.f
        for _ in range(int(substeps)):
            y = y @ step + drive + dt * f(y)
        return y

    def euler_error(self, tau: float, substeps: int) -> float:
        """A bound :math:`\\rho` on the distance between the Euler scheme and the solution after
        the time ``tau``, from the same point of the cube, for any input held on each substep
        (R-0165, item 2):
        :math:`\\rho = \\tfrac12 \\Delta t^2 L V \\sum_{i < n} e^{\\lambda i \\Delta t}` with
        ``lipschitz`` :math:`L` and ``speed`` :math:`V`."""
        dt = self._dt(tau, substeps)
        total = np.exp(self.one_sided_lipschitz * dt * np.arange(int(substeps))).sum()
        return float(0.5 * dt**2 * self.lipschitz * self.speed * total)


def reaction_diffusion(
    points: int, reaction: Reaction, inputs, *, sigma: float = 1.0, length: float = 1.0,
    values=(0.0, 1.0),
) -> DiffusionSystem:  # fmt: skip
    """:math:`\\partial_t y = \\sigma \\partial_{xx} y + f(y)` on :math:`[0, L]` with the boundary
    values :math:`y(t, 0) = u_0`, :math:`y(t, L) = u_L` as inputs, at the ``points`` inner nodes
    :math:`x_j = j h`, :math:`h = L / (M + 1)`, by centred differences (Sec. 2.1 of the source).

    ``inputs`` (m, 2): the pairs :math:`(u_0, u_L)`; a plain list of numbers means
    :math:`u_0 = u_L`."""
    M = int(points)
    if M < 1 or not sigma > 0 or not length > 0:
        raise ValueError("points, sigma and length must be positive")
    U = np.asarray(inputs, float)
    if U.ndim == 1:
        U = np.stack([U, U], axis=1)
    c = float(sigma) * ((M + 1) / float(length)) ** 2
    A = c * (np.eye(M, k=1) + np.eye(M, k=-1) - 2 * np.eye(M))
    B = np.zeros((M, 2))
    B[0, 0] += c
    B[-1, 1] += c
    return DiffusionSystem(A, B, reaction, U, values, f"reaction_diffusion_{M}")


# ------------------------------------------------------------------ the source's Euler bound


def source_euler_error(t, e0: float, C: float, lam: float) -> np.ndarray:
    """:math:`\\delta_{e_0}(t)` for :math:`\\lambda < 0` (Def. 4 and Prop. 1 of the source): the
    source's bound on the distance between the solution and one Euler step of length ``t`` when
    the starting points are ``e0`` apart, with ``C`` :math:`= \\sup_S L \\|f\\|`."""
    if not lam < 0:
        raise ValueError("lam must be negative")
    t = np.asarray(t, float)
    g = t**2 + 2 * t / lam - 2 / lam**2 * np.expm1(lam * t)
    return np.sqrt(e0**2 * np.exp(lam * t) + (C / lam) ** 2 * np.maximum(g, 0))


def source_substep_limit(e0: float, C: float, lam: float) -> float:
    """:math:`G (1 - \\alpha)`, the longest Euler step for which Lemma 1 of the source proves
    :math:`\\delta_{e_0} \\le e_0`; ValueError when :math:`|\\lambda| G / 4 \\ge 1`."""
    G = np.sqrt(3) * e0 * abs(lam) / C
    q = abs(lam) * G / 4
    if not (lam < 0 and q < 1):
        raise ValueError("Lemma 1 needs lam < 0 and |lam| G < 4")
    return float(G * (np.sqrt(1 + q * q) - q))


# ------------------------------------------------------------------ certificates of a plan


@dataclass(frozen=True, eq=False)
class PlanCertificate:
    """What a plan does on one system (:func:`certify_plan`).

    ``states`` (k + 1, M): the simulated states at the switching times; ``radius`` (k + 1,): every
    solution that starts in the cube within ``radius[0]`` of ``states[0]`` is within ``radius[j]``
    of ``states[j]`` after ``j`` periods; ``distance``: from the last simulated state to the
    goal."""

    states: np.ndarray
    radius: np.ndarray
    distance: float

    @property
    def upper(self) -> float:
        """Proven bound on the final distance to the goal of every such solution."""
        return float(self.distance + self.radius[-1])

    @property
    def guarantee(self) -> Guarantee:
        """The claim ``upper`` with its assumptions."""
        return Guarantee(
            ErrorBound(metric="||y(T) - goal||_2", value=self.upper),
            assumptions=_assumptions(),
            sources=(Citation(SOURCE, "Sec. 2.2, 2.4 (Euler scheme, one-sided Lipschitz)"),),
            results=(RESULT,),
            status="new_unproven",
            note="open-loop plan, the starts of a ball that lie in the cube, the space-discretised "
            "equation",
        )


def _assumptions() -> tuple:
    return (
        Assumption("reaction", "the given bounds on f' and f'' hold", certified=False),
        Assumption("initial_state", "the initial state lies in the cube", certified=False),
        Assumption("held_input", "the input is constant on each period, without disturbance"),
        Assumption(
            "space_grid", "the system is the space-discretised equation, not the partial "
            "differential equation", certified=False,
        ),
        Assumption("rounding", "floating-point rounding is not bounded", certified=False),
    )  # fmt: skip


def certify_plan(
    system: DiffusionSystem, y0, modes, goal, *, tau: float, substeps: int, radius: float = 0.0
) -> PlanCertificate:
    """One simulation of the plan ``modes`` (one mode per period ``tau``) from ``y0``, with a proven
    radius around it (R-0165, item 6). It covers every initial state in the cube within ``radius``
    of ``y0``; the bounds on the reaction say nothing outside the cube.

    The radius grows by at most :math:`\\tfrac12 \\Delta t^2 L \\|F(\\tilde y_i)\\|` in the Euler
    step at :math:`\\tilde y_i` and shrinks by :math:`e^{\\lambda \\Delta t}`. No grid of the state
    space and no reduced model enter, so ``system`` may have many space points."""
    dt = system._dt(tau, substeps)
    lam, L = system.one_sided_lipschitz, system.lipschitz
    shrink = float(np.exp(lam * dt))
    y = np.array(np.broadcast_to(np.asarray(y0, float), (system.size,)))
    if not np.all(system.domain.contains(y)):
        raise ValueError("y0 lies outside the cube")
    if not radius >= 0:
        raise ValueError("radius must be >= 0")
    r = float(radius)
    states, radii = [y], [r]
    for m in np.asarray(modes, int).reshape(-1):
        if not 0 <= m < system.n_modes:
            raise ValueError(f"no mode {m}")
        for _ in range(int(substeps)):
            v = system.vector_field(y, m)
            r = shrink * r + 0.5 * dt**2 * L * max(1.0, shrink) * float(np.linalg.norm(v))
            y = y + dt * v
        states.append(y)
        radii.append(r)
    return PlanCertificate(
        np.array(states), np.array(radii), float(np.linalg.norm(y - np.asarray(goal, float)))
    )


# ------------------------------------------------------------------ planning on a grid


@dataclass(frozen=True, eq=False)
class HorizonPlan:
    """A plan of :class:`HorizonPlanner`.

    ``modes``: one mode per period; ``grid_value``: the distance to the goal the plan reaches in
    the grid model; ``layers``: number of grid points met at each stage; ``certificate``: what the
    plan achieves (:func:`certify_plan`); ``lower``: no plan of the same form (words of the
    planner's length) ends closer to the goal than this, from any initial state in the cube that
    lies in the ball."""

    modes: np.ndarray
    grid_value: float
    layers: tuple
    certificate: PlanCertificate
    lower: float

    @property
    def upper(self) -> float:
        """Proven bound on the final distance to the goal."""
        return self.certificate.upper


@dataclass(frozen=True, eq=False)
class HorizonPlanner:
    """The procedure :math:`PROC_k^\\varepsilon` of the source (Sec. 2.3): dynamic programming on
    the grid :math:`X` of the cube with ``cells`` intervals per axis, every Euler image rounded to
    the nearest grid point.

    ``word``: number of modes applied in a row between two roundings (the extended modes of
    Remark 5). Only the grid points that a plan can meet are computed, so the grid itself is never
    stored."""

    diffusion: DiffusionSystem
    tau: float
    cells: int
    substeps: int = 100
    word: int = 1

    def __post_init__(self):
        if int(self.cells) < 1 or int(self.word) < 1:
            raise ValueError("cells and word must be >= 1")
        self.diffusion._dt(self.tau, self.substeps)

    @property
    def spacing(self) -> float:
        """Distance :math:`\\eta` of neighbouring grid points along an axis."""
        a, b = self.diffusion.values
        return (b - a) / int(self.cells)

    @property
    def rounding(self) -> float:
        """:math:`\\varepsilon = \\sqrt M \\eta / 2`: no state is further from the grid."""
        return float(np.sqrt(self.diffusion.size) * self.spacing / 2)

    @property
    def euler_error(self) -> float:
        """:math:`\\rho` for one word (:meth:`DiffusionSystem.euler_error`)."""
        p = int(self.word)
        return self.diffusion.euler_error(p * self.tau, p * int(self.substeps))

    def precision(self, stages: int, e0: float | None = None) -> np.ndarray:
        """:math:`e_0, \\dots, e_k` with :math:`e_{j+1} = e^{\\lambda p \\tau} e_j + \\rho +
        \\varepsilon`: a solution in the cube and the grid model that start within ``e0``
        (default :math:`\\varepsilon`) and use the same words of ``word`` :math:`= p` modes are
        within :math:`e_j` after ``j`` words (R-0165, item 3)."""
        c = np.exp(self.diffusion.one_sided_lipschitz * self.tau * int(self.word))
        e = [self.rounding if e0 is None else float(e0)]
        for _ in range(int(stages)):
            e.append(c * e[-1] + self.euler_error + self.rounding)
        return np.array(e)

    def points(self, index) -> np.ndarray:
        """The grid points with integer coordinates ``index``."""
        return self.diffusion.values[0] + self.spacing * np.asarray(index, float)

    def nearest(self, y) -> np.ndarray:
        """Integer coordinates of the grid point nearest to each row of ``y``."""
        k = np.rint((np.asarray(y, float) - self.diffusion.values[0]) / self.spacing)
        return np.clip(k, 0, int(self.cells)).astype(np.int64)

    def successors(self, index) -> np.ndarray:
        """(N, m^p, M): the rounded Euler image of each grid point under every word; word ``w`` has
        the digits of ``w`` in base ``m``, first mode first."""
        D = self.diffusion
        Y = self.points(np.atleast_2d(index))[:, None]
        for _ in range(int(self.word)):
            flat = Y.reshape(-1, D.size)
            Y = np.stack(
                [D.euler(flat, m, self.tau, self.substeps) for m in range(D.n_modes)], axis=1
            ).reshape(len(Y), -1, D.size)
        return self.nearest(Y)

    def plan(self, y0, periods: int, goal, radius: float = 0.0) -> HorizonPlan:
        """A plan of ``periods`` periods that brings the state from ``y0`` close to ``goal`` (a
        number or a vector); it is fixed in advance and does not measure the state. ``radius``:
        the guarantee covers every initial state in the cube within this distance of ``y0``."""
        D, p = self.diffusion, int(self.word)
        k, rest = divmod(int(periods), p)
        if k < 1 or rest:
            raise ValueError(f"periods must be a positive multiple of word = {p}")
        y0 = np.array(np.broadcast_to(np.asarray(y0, float), (D.size,)))
        goal = np.broadcast_to(np.asarray(goal, float), (D.size,))
        layers, moves = [self.nearest(y0[None])], []
        for _ in range(k):
            S = self.successors(layers[-1])
            pts, inv = np.unique(S.reshape(-1, D.size), axis=0, return_inverse=True)
            layers.append(pts)
            moves.append(inv.reshape(S.shape[:2]))
        value = np.linalg.norm(self.points(layers[-1]) - goal, axis=1)
        best = []
        for nxt in moves[::-1]:
            W = value[nxt]
            # equal up to rounding is a tie, so that the plan is the same on every machine
            choice = np.argmax(W <= W.min(axis=1, keepdims=True) + 1e-12, axis=1)
            best.append(choice)
            value = W[np.arange(len(W)), choice]
        i, modes = 0, []
        for nxt, choice in zip(moves, best[::-1]):
            w = int(choice[i])
            i = nxt[i, w]
            modes += [w // D.n_modes**q % D.n_modes for q in range(p - 1, -1, -1)]
        cert = certify_plan(D, y0, modes, goal, tau=self.tau, substeps=self.substeps, radius=radius)
        e0 = float(np.linalg.norm(self.points(layers[0][0]) - y0)) + float(radius)
        lower = max(0.0, float(value[0]) - self.precision(k, e0)[-1])
        return HorizonPlan(
            np.array(modes), float(value[0]), tuple(len(z) for z in layers), cert, lower
        )

    def symbolic_model(self, max_points: int = 5_000_000):
        """The same grid model on the whole cube as the symbolic model of Girard, Pola and Tabuada
        2010 (:class:`~ddma.methods.switched_symbolic.SwitchedSymbolicModel`, R-0044), with the
        Euclidean distance as common incremental Lyapunov function. Its single precision
        :math:`(\\varepsilon + \\rho) / (1 - e^{\\lambda \\tau})` holds for all times and is the
        limit of :meth:`precision`. Needs :math:`\\lambda < 0`, ``word`` = 1 and a grid that
        contains 0."""
        from .switched_symbolic import SwitchedCertificate, build_switched_model

        D, lam = self.diffusion, self.diffusion.one_sided_lipschitz
        if int(self.word) != 1:
            raise ValueError("the symbolic model has one mode per transition: word must be 1")
        if not lam < 0:
            raise ValueError("needs a negative one-sided Lipschitz constant")
        k0 = D.values[0] / self.spacing
        if abs(k0 - round(k0)) > 1e-9:
            raise ValueError("0 must be a grid point when the grid is continued")
        cert = SwitchedCertificate(
            (np.eye(D.size),) * D.n_modes, "continuous", np.full(D.n_modes, -lam),
            (2**D.size,) * D.n_modes, D.domain, "given",
        )  # fmt: skip
        flows = [lambda Y, m=m: D.euler(Y, m, self.tau, self.substeps) for m in range(D.n_modes)]
        return build_switched_model(
            flows, cert, D.domain, eta=self.rounding + self.euler_error, tau=self.tau,
            flow_error=self.euler_error, flow_error_certified=True, max_points=max_points,
        )  # fmt: skip


# ------------------------------------------------------------------ two space grids


def pair_average(points: int) -> np.ndarray:
    """(M, 2M): the mean of each pair of neighbouring entries. The source's :math:`\\Pi` (Sec. 2.5)
    is :math:`\\sqrt 2` times this matrix and does not keep constant profiles."""
    return np.kron(np.eye(int(points)), [[0.5, 0.5]])


def interpolation(coarse: int, fine: int) -> np.ndarray:
    """(coarse, fine): linear interpolation of a profile given at the ``fine`` inner nodes of an
    interval, at its ``coarse`` inner nodes. Needs ``fine >= coarse``, so that no boundary value
    enters."""
    n, N = int(coarse), int(fine)
    if not 1 <= n <= N:
        raise ValueError("needs 1 <= coarse <= fine")
    P = np.zeros((n, N))
    for i in range(n):
        q, r = divmod((i + 1) * (N + 1), n + 1)  # position q + r / (n + 1) in fine cells
        P[i, q - 1] = 1 - r / (n + 1)
        if r:
            P[i, q] = r / (n + 1)
    return P


@dataclass(frozen=True, eq=False)
class ProjectionBall:
    """The relation :math:`\\{(y_2, y_1) : \\|\\Pi y_2 - y_1\\| \\le \\varepsilon\\}` between the
    states of a fine and a coarse system."""

    projection: np.ndarray
    radius: float
    name: str = field(default="projection_ball", init=False)

    def contains(self, x_c, x_a) -> bool:
        """Whether the pair (fine state, coarse state) is related."""
        d = self.projection @ np.asarray(x_c, float) - np.asarray(x_a, float)
        return bool(np.linalg.norm(d) <= self.radius)

    def abstract_state(self, x_c) -> np.ndarray:
        """:math:`\\Pi y_2`, one of the related coarse states."""
        return self.projection @ np.asarray(x_c, float)

    #: many coarse states are related to one fine state
    single_valued = False

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "witness", "name": self.name, "projection": self.projection.tolist(),
            "radius": float(self.radius),
        }  # fmt: skip


@dataclass(frozen=True, eq=False)
class SpaceReduction:
    """A ``fine`` and a ``coarse`` space grid of the same equation, compared through
    ``projection`` :math:`\\Pi` (default :func:`interpolation`), whose rows are weights:
    non-negative with sum 1.

    The source uses :math:`\\sqrt 2` times :func:`pair_average`. With that matrix its bound (Thm. 3)
    is false: a constant profile :math:`y_2 \\equiv s` is mapped to :math:`\\sqrt 2 s`, while the
    coarse system stays at :math:`s` (R-0165, item 4). Such a matrix is refused."""

    fine: DiffusionSystem
    coarse: DiffusionSystem
    projection: np.ndarray | None = None

    def __post_init__(self):
        F, G = self.fine, self.coarse
        P = self.projection
        P = interpolation(G.size, F.size) if P is None else np.array(P, float)
        if P.shape != (G.size, F.size):
            raise ValueError(f"projection must be ({G.size}, {F.size})")
        if np.any(P < 0) or not np.allclose(P.sum(axis=1), 1, rtol=0, atol=1e-12):
            raise ValueError("the rows of the projection must be weights (>= 0, sum 1)")
        if not np.array_equal(F.inputs, G.inputs) or F.values != G.values:
            raise ValueError("the two systems need the same inputs and the same values")
        if F.reaction is not G.reaction:
            raise ValueError("the two systems need the same reaction")
        P.setflags(write=False)
        object.__setattr__(self, "projection", P)

    def residual(self, y, mode) -> np.ndarray:
        """:math:`r = \\Pi F_2(y, u) - F_1(\\Pi y, u)` for rows ``y`` of fine states."""
        P = self.projection
        y = np.asarray(y, float)
        return self.fine.vector_field(y, mode) @ P.T - self.coarse.vector_field(y @ P.T, mode)

    def residual_bound(self) -> float:
        """A bound :math:`D` on :math:`\\|r\\|` over the fine cube and all inputs, entry by entry:
        the affine part by its largest value on the cube, the reaction part by
        :math:`\\tfrac12 \\sup|f''|` times the largest variance of the weights."""
        P, F, G = self.projection, self.fine, self.coarse
        a, b = F.values
        Q = P @ F.A - G.A @ P
        d = F._drive @ P.T - G._drive
        mid, half = (a + b) / 2 * Q.sum(axis=1), (b - a) / 2 * np.abs(Q).sum(axis=1)
        affine = np.abs(d + mid).max(axis=0) + half
        p = np.maximum(P.max(axis=1), 0.5)
        jensen = 0.5 * F.reaction.curvature * (b - a) ** 2 * p * (1 - p)
        return float(np.linalg.norm(affine + jensen))

    @property
    def error_bound(self) -> float:
        """:math:`D / |\\lambda_1|`: if :math:`\\|\\Pi y_2(0) - y_1(0)\\|` is at most this, it stays
        so for all times under the same inputs (R-0165, item 5). Needs :math:`\\lambda_1 < 0`."""
        lam = self.coarse.one_sided_lipschitz
        if not lam < 0:
            raise ValueError("needs a negative one-sided Lipschitz constant of the coarse system")
        return self.residual_bound() / -lam

    @property
    def vacuous(self) -> bool:
        """Whether :attr:`error_bound` says nothing: it is not below the diameter of the coarse
        cube."""
        a, b = self.coarse.values
        return self.error_bound >= np.sqrt(self.coarse.size) * (b - a)

    def as_abstraction(self, tau: float, substeps: int = 100) -> Abstraction:
        """The record from the fine to the coarse system, both sampled with the period ``tau``: an
        approximate bisimulation, stored as a two-sided alternating simulation with the coarse
        system on the left, the same input and precision :attr:`error_bound`. The fine system's
        output is :math:`\\Pi y_2`. Every coarse state needs a fine one with that projection; ddma
        checks the sufficient condition that no fine entry enters two coarse ones. The relation is
        about the exact sampled systems; the two systems of the record integrate them numerically
        with ``substeps`` steps per period."""
        for part in (self.fine, self.coarse):
            part._dt(tau, substeps)  # also keeps the Runge-Kutta scheme stable
        P, eps = self.projection, self.error_bound
        if np.any((P > 0).sum(axis=0) > 1):
            raise ValueError("a fine entry enters two coarse ones: the projection may not be onto")
        fine = replace(
            self.fine.system(),
            output_space=self.coarse.domain,
            output_map=lambda y: np.asarray(y, float) @ P.T,
        )
        relation = Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(eps),
            witness=ProjectionBall(P, eps),
            interface=SameInput(),
            two_sided=True,
        )
        note = "bound not below the diameter of the coarse cube: vacuous" if self.vacuous else ""
        g = Guarantee(
            RelationHolds(relation),
            assumptions=(
                *_assumptions(),
                Assumption(
                    "integration",
                    f"the Runge-Kutta solution with {int(substeps)} steps per period equals the "
                    "exact one; its error is not bounded",
                    certified=False,
                ),
            ),
            sources=(Citation(SOURCE, "Sec. 2.5; Thm. 3 corrected"),),
            results=(RESULT,),
            status="new_unproven",
            note=note,
        )
        return Abstraction(
            fine.discretize(tau, substeps),
            self.coarse.system().discretize(tau, substeps),
            relation,
            (g,),
            Method(
                "ddma.reaction_diffusion.space_reduction",
                parameters={"fine": self.fine.size, "coarse": self.coarse.size},
            ),
        )
