"""Data-driven growth bounds and finite abstractions of sampled continuous-time systems.

Method of Ajeleye, Lavaei and Zamani (IEEE L-CSS 7, 2023, ``ajeleye2023datadriven``),
built on the growth-bound abstractions of Reissig, Weber and Rungger (TAC 2017,
``reissig2017feedback``). The concrete system is

    dx/dt = f(x, u) + w(t),   w(t) in W = [-w_bar, w_bar]   (the paper writes lambda, Lambda),

with f unknown, inputs held constant over a sampling time tau, and the sampled flow
xi(x, u, w) (the state at time tau) observed through data. For each state cell and
abstract input, a matrix Theta in R^{n x n}_{>=0} is fitted from data so that the growth
bound (paper Eq. (6))

    chi(s) = Theta (s + w_bar * tau)

satisfies |xi(x, u, w1) - xi(x_hat, u, w2)| <= chi(|x - x_hat|) on the cell
(paper Eq. (3)). The finite abstraction then has a transition from a cell to every cell met
by the box c (+) [-chi(r), chi(r)] around the successor c of the cell centre, and the cells
are related to the concrete states by a feedback refinement relation (paper Def. 6, Thm. 1;
the growth-bound abstractions of Reissig et al. 2017, Sec. VIII, Thm. VIII.4). Cells are the
half-open cells of :class:`ddma.RectangularPartition`.

The fit is the scenario program (13) of the paper. It is a linear program, and it splits
into one small linear program per row of Theta (derived here, not stated in the paper).

The guarantee rests on Lipschitz constants L_x, L_w of the sampled flow (paper Eq. (7))
that the user supplies; the paper assumes them correct (Remark 2). Two bias terms are
offered:

- ``bias="paper"``: varrho = 4 (L_x d + L_w ||w_bar||) (paper Eq. (14), Thm. 2), with d
  the sub-cell size. Its proof needs ||Theta|| <= L_x (paper Lemma 1), which the fitted Theta
  can violate (see ``docs/methods/ajeleye2023.md``), so this variant is kept for
  reproducing the paper and is marked accordingly.
- ``bias="corrected"`` (default): varrho = 2 (L_x d + 2 L_w ||w_bar||) and the data
  distances |x_l - x_l'| are replaced by max(|x_l - x_l'| - 2 d, 0), a lower bound over the
  two sub-cells, so no bound on Theta is needed. New result R-0027 of the theory register:
  for every non-negative Theta that satisfies the constraints (optimal or not), chi is a
  growth bound on the cell and the abstraction is related to the sampled system by a
  feedback refinement relation. Its proof was checked by an independent review and is not
  published, so guarantees stay ``new_unproven`` in code.

Grid optimisation (paper Sec. III-D, Eq. (16), after Weber, Rungger and Reissig 2017):
:func:`optimal_grid` picks the cell widths of a given cell volume that minimise the
expected number of transitions predicted from fitted matrices, :func:`optimise_grid` fits
them on an initial grid first (the paper's procedure). The grid does not touch soundness:
the guarantee of the abstraction built on the chosen grid is the same as on any grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable

import numpy as np

from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.guarantees import (
    Assumption,
    Citation,
    Guarantee,
    RelationHolds,
    SpecificationSatisfied,
)
from ..core.system.timedomain import DiscreteTime
from ..synthesis.controllers import Controller, safety
from .symbolic import GridAbstraction

__all__ = [
    "BIASES",
    "FIT_SOLVERS",
    "LipschitzBounds",
    "subcell_points",
    "bias_term",
    "fit_growth_matrix",
    "growth_bound",
    "GrowthBoundAbstraction",
    "growth_bound_samples",
    "growth_bound_sampling",
    "build_growth_bound_abstraction",
    "GrowthBoundController",
    "safety_controller",
    "grid_coefficients",
    "optimal_grid",
    "GridChoice",
    "optimise_grid",
]

BIASES = ("corrected", "paper")
#: solvers of the scenario program in :func:`fit_growth_matrix`
FIT_SOLVERS = ("simplex", "highs")
SOURCE = Citation("ajeleye2023datadriven", "Sec. III, Thm. 2, Eqs. (6), (13), (14)")
FRR_SOURCE = Citation(
    "reissig2017feedback", "Defs. VIII.2, VIII.3, Thm. VIII.4 (Thm. 1 of the source)"
)
REFINE_SOURCE = Citation("reissig2017feedback", "Thm. VI.3 (refined controller C o Q)")
SAFETY_SOURCE = Citation("tabuada2009verification", "Thm. 6.6 (maximal fixed point)")
GRID_SOURCE = Citation("ajeleye2023datadriven", "Sec. III-D, Eq. (16), Thm. 3")
GRID_WEBER_SOURCE = Citation("weber2017optimized", "eqs. (2), (23)-(24), Thms. V.1, V.4")


@dataclass(frozen=True)
class LipschitzBounds:
    """Lipschitz constants of the sampled flow in the infinity norm (paper Eq. (7)).

    ``L_x``: |xi(x, u, w) - xi(x', u, w)|_inf <= L_x |x - x'|_inf.
    ``L_w``: |xi(x, u, w1) - xi(x, u, w2)|_inf <= L_w sup_t |w1(t) - w2(t)|_inf.
    ``origin``: ``"given"`` or ``"estimated"``; ``certified``: False when they are not
    known to hold; defaults to False for estimated constants, True for given ones.
    """

    L_x: float
    L_w: float
    origin: str = "given"
    certified: bool | None = None

    def __post_init__(self):
        if self.certified is None:  # estimated constants are not certified unless stated
            object.__setattr__(self, "certified", self.origin != "estimated")
        if self.origin not in ("given", "estimated"):
            raise ValueError("origin must be 'given' or 'estimated'")
        if not (self.L_x >= 0 and self.L_w >= 0):
            raise ValueError("Lipschitz constants must be non-negative")

    def assumption(self) -> Assumption:
        """The assumption a guarantee built from these constants rests on."""
        return Assumption(
            name="flow_lipschitz",
            statement=(
                "|xi(x,u,w1) - xi(x',u,w2)|_inf <= L_x |x - x'|_inf + L_w ||w1 - w2||_[0,tau]"
            ),
            origin=self.origin,
            parameters={"L_x": float(self.L_x), "L_w": float(self.L_w)},
            certified=self.certified,
            source=Citation("ajeleye2023datadriven", "Eq. (7), Remark 2"),
        )


def subcell_points(lo, hi, k: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """One point in each of the k^n sub-cells of the box [lo, hi] (paper Thm. 2, Fig. 1).

    With ``rng`` the point is drawn uniformly in its sub-cell, else it is the sub-cell
    centre. Every point of the box then lies within the sub-cell width (infinity norm) of
    the point of its own sub-cell, or within half of it for centres. Returns (k^n, n).
    """
    lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    if k < 1:
        raise ValueError("k must be at least 1")
    w = (hi - lo) / k
    idx = np.stack(np.meshgrid(*[np.arange(k)] * lo.size, indexing="ij"), -1).reshape(-1, lo.size)
    off = 0.5 if rng is None else rng.uniform(size=idx.shape)
    return lo + (idx + off) * w


def bias_term(L_x: float, L_w: float, d, w_bar, kind: str = "paper") -> np.ndarray:
    """Constant part of the bias of the scenario constraints, a vector of length n.

    ``d``: bound on |x - x_l|_inf between a cell point and the data point of its sub-cell
    (the sub-cell width eta_hat in the paper). ``kind="paper"``: 4 (L_x d + L_w
    ||w_bar||_inf) 1 (paper Eq. (14), with the norm the Lipschitz constants are stated
    in). ``kind="corrected"``: 2 (L_x d + 2 L_w ||w_bar||_inf) 1; the remaining part,
    2 d Theta 1, depends on Theta and enters the program itself (see
    :func:`fit_growth_matrix`).
    """
    w_bar = np.atleast_1d(np.asarray(w_bar, float))
    lam = float(np.max(np.abs(w_bar)))
    d = float(np.max(d))
    if kind == "paper":
        val = 4.0 * (L_x * d + L_w * lam)
    elif kind == "corrected":
        val = 2.0 * (L_x * d + 2.0 * L_w * lam)
    else:
        raise ValueError(f"kind must be one of {BIASES}")
    return np.full(w_bar.size, val)


def _bias_setup(widths, k: int, sampled: bool, bias: str, lipschitz, w_bar):
    """``(varrho, d_corr)`` of the scenario program for cells of side ``widths`` with
    ``k`` sub-cells per axis; ``sampled``: arbitrary points of the sub-cells (else
    centres)."""
    w_sub = np.asarray(widths, float) / k
    # bound on |x - x_l|_inf for x in a sub-cell and x_l its data point
    d = float(np.max(w_sub if sampled else w_sub / 2.0))
    # paper Eq. (14) uses the sub-cell size eta_hat itself, whatever the sample points
    d_bias = float(np.max(w_sub)) if bias == "paper" else d
    varrho = bias_term(lipschitz.L_x, lipschitz.L_w, d_bias, w_bar, bias)
    return varrho, (d if bias == "corrected" else 0.0)


def _pairs(n_pts: int):
    # all pairs l <= l', the pairs l = l' included (paper Eq. (13): all l, l-bar)
    i, j = np.triu_indices(n_pts, k=0)
    return i, j


def fit_growth_matrix(
    X,
    Xp,
    w_bar,
    tau: float,
    varrho,
    d: float = 0.0,
    theta_max: float = 1e6,
    solver: str = "simplex",
) -> np.ndarray:
    """Solve the scenario program (13) of the paper for one cell and input.

    Minimise sum(Theta) over 0 <= Theta <= theta_max subject to, for every pair of data
    points (l, l'),

        |x'_l - x'_l'| + varrho <= Theta (max(|x_l - x_l'| - 2 d 1, 0) + w_bar tau).

    ``d = 0`` is the paper's program; ``d > 0`` (``bias="corrected"``, with d the bound on
    |x - x_l| between a cell point and the data point of its sub-cell) replaces |x_l - x_l'|
    by a lower bound on |x1 - x2| over the two sub-cells, which is what the proof needs
    without the paper's Lemma 1. Row i of Theta appears only in row i of the constraints, so the
    program is solved as n linear programs with n variables each.

    ``solver``: ``"simplex"`` (default) is ddma's simplex method for such small programs
    (``ddma.numerics._small_lp``, compiled kernel or NumPy with identical results; no SciPy
    needed), ``"highs"`` the general solver HiGHS through SciPy (``ddma[lp]``), as before
    ddma 2026-12. Both aim at an optimal point; in tests their optimal values agree to
    rounding, and where the optimum is not unique they can pick different optimal points.
    A row the simplex does not finish within its step limit, or reports infeasible while
    the exact test (A theta_max 1 >= b) says otherwise, is passed to HiGHS (needs SciPy).
    ``theta_max=None``: no upper bound.

    A solver meets the constraints only up to its tolerance, while the guarantee (theory
    register R-0027) needs them to hold. So each row is repaired after solving: negative
    entries are set to zero and, if some constraint is still violated by v > 0, v divided by
    the smallest row sum of the coefficients of the violated constraints is added to every
    entry of the row (all coefficients are non-negative, so this restores them), until the
    constraints hold as evaluated in floating point (an error if that fails). The change
    is of the order of the solver's tolerance; the repaired row may exceed ``theta_max``
    by that much.

    Raises ``ValueError`` if some row is infeasible (e.g. w_bar tau = 0 with varrho > 0:
    the pairs l = l' then ask Theta 0 >= varrho).
    """
    if solver not in FIT_SOLVERS:
        raise ValueError(f"solver must be one of {FIT_SOLVERS}")
    X, Xp = np.asarray(X, float), np.asarray(Xp, float)
    n = X.shape[1]
    w_bar = np.broadcast_to(np.asarray(w_bar, float), (n,))
    varrho = np.broadcast_to(np.asarray(varrho, float), (n,))
    i, j = _pairs(X.shape[0])
    A = np.maximum(np.abs(X[i] - X[j]) - 2.0 * d, 0.0) + w_bar * tau  # (P, n)
    B = np.abs(Xp[i] - Xp[j]) + varrho  # (P, n), right-hand sides per row
    theta = np.zeros((n, n))
    a_sum = A.sum(axis=1)  # A (delta 1) = delta a_sum
    eps = np.finfo(float).eps
    from ..numerics._small_lp import FEASIBLE, INFEASIBLE, OPTIMAL, solve_rows

    t_max = np.inf if theta_max is None else float(theta_max)
    if solver == "simplex":
        rows, status = solve_rows(A, B, t_max)
    else:  # no status: every row goes to HiGHS
        rows, status = np.zeros((n, n)), np.full(n, -1)
    for r in range(n):
        if status[r] in (OPTIMAL, FEASIBLE):
            row = np.maximum(rows[r], 0.0)
        else:
            if status[r] == INFEASIBLE and np.any(A @ np.full(n, t_max) < B[:, r]):
                # exact test: A >= 0, so the program is feasible iff theta = theta_max 1 is
                raise ValueError(f"scenario program infeasible for row {r}")
            # HiGHS: asked for, or the simplex stopped or doubted infeasibility
            try:
                from scipy.optimize import linprog
            except ImportError as exc:
                raise RuntimeError(
                    f"the small simplex did not solve row {r} (status {int(status[r])}); "
                    "install SciPy (pip install ddma[lp]) for the HiGHS fallback"
                ) from exc
            res = linprog(
                np.ones(n),
                A_ub=-A,
                b_ub=-B[:, r],
                bounds=[(0.0, None if np.isinf(t_max) else t_max)] * n,
                method="highs",
            )
            if res.status != 0:
                raise ValueError(f"scenario program infeasible for row {r}: {res.message}")
            row = np.maximum(res.x, 0.0)
        for _ in range(100):  # repair: make the constraints hold as evaluated
            viol = B[:, r] - A @ row
            v = float(viol.max())
            if v <= 0.0:
                break
            s = float(a_sum[viol > 0.0].min())
            if s <= 0.0:  # a violated constraint without coefficients cannot be repaired
                raise ValueError(f"scenario program infeasible for row {r}")
            # at least a few units in the last place, so that the row really moves
            row = row + max(v / s * (1.0 + 1e-9), 4.0 * eps * float(row.max()))
        else:
            raise ValueError(f"could not make the constraints of row {r} hold exactly")
        theta[r] = row
    return theta


def growth_bound(theta, s, w_bar, tau: float) -> np.ndarray:
    """The growth bound chi(s) = Theta (s + w_bar tau) of paper Eq. (6)."""
    return np.asarray(theta, float) @ (np.asarray(s, float) + np.asarray(w_bar, float) * tau)


@dataclass(eq=False)
class GrowthBoundAbstraction(GridAbstraction):
    """A finite abstraction built from data-driven growth bounds (paper Alg. 1): a
    :class:`ddma.methods.symbolic.GridAbstraction` with the fitted data and its own guarantee.

    Attributes match what :class:`ddma.core.GridFiniteSystem` reads: ``X`` (state
    partition), ``U`` (input points), and per (cell, input) pair ``enabled``, ``first``,
    ``last`` (the index box of successor cells). A pair whose reach box leaves the state
    box is disabled (Reissig et al. 2017, the overflow convention of SCOTS).

    ``theta`` (n_cells, n_inputs, n, n) holds the fitted matrices, ``reach`` the reach-box
    radii, ``center_succ`` the observed successors of the cell centres,
    ``n_samples`` the data used per pair (excluding the centre trajectory), and
    ``centre_samples`` whether the samples are the sub-cell centres (else arbitrary points
    of the sub-cells, which the source's Thm. 2 does not cover).
    """

    X: RectangularPartition
    U: FinitePointPartition
    tau: float
    w_bar: np.ndarray
    lipschitz: LipschitzBounds
    bias: str
    theta: np.ndarray
    reach: np.ndarray
    center_succ: np.ndarray
    enabled: np.ndarray
    first: np.ndarray
    last: np.ndarray
    n_samples: int
    time: Any = None
    lazy: bool = False
    centre_samples: bool = True

    def __post_init__(self):
        if self.time is None:  # one abstract step per sampling period
            self.time = DiscreteTime(period=self.tau)

    method_name = "ddma.growth_bound"

    def method_parameters(self) -> dict:
        """Plain parameters of the method for :meth:`as_abstraction`."""
        return {
            "cells": [int(k) for k in self.X.shape],
            "n_inputs": int(self.n_inputs),
            "tau": float(self.tau),
            "w_bar": self.w_bar.tolist(),
            "bias": self.bias,
            "n_samples": int(self.n_samples),
            "centre_samples": bool(self.centre_samples),
        }

    @cached_property
    def relation(self):
        """The feedback refinement relation R = {(x, q) : x in X_q} from the sampled system
        to the abstraction (concrete system on the left; abstract input p answered by the
        input point u_p); one object per abstraction (do not reassign ``X`` or ``U``)."""
        from ..core.relation.relations import CellInputs, CellMembership, Relation

        # a feedback refinement relation has no output condition (Reissig et al. 2017,
        # Def. V.2; relation_kinds.json)
        return Relation(
            "feedback_refinement",
            "concrete",
            None,
            witness=CellMembership(self.X),
            interface=CellInputs(self.U),
        )

    @property
    def data_basis(self):
        """The drawn transitions the matrices were fitted on (:class:`ddma.core.DataBasis`,
        response ``"changes"``, CR-11); the successors of the cell centres are not part of
        it. Carried by :attr:`guarantee`."""
        return sampled_data_basis(
            self, "draws of the sub-cell points; cell-centre successors not included"
        )

    @property
    def guarantee(self) -> Guarantee:
        """Feedback refinement from the sampled system to this abstraction.

        Published for ``bias="paper"`` with sub-cell centres as samples, as far as the
        source goes, with the note that its proof depends on paper Lemma 1; with other
        sample points the source does not cover it and its inequality (3) can fail, so the
        status is ``new_unproven``. For ``bias="corrected"`` it rests on the new result
        R-0027 (proof reviewed, not published), so its status is ``new_unproven`` too.
        """
        lam = Assumption(
            name="disturbance_bounds",
            statement="w(t) in [-w_bar, w_bar] for all t",
            parameters={"w_bar": self.w_bar.tolist()},
        )
        claim = RelationHolds(self.relation)
        assumptions = (self.lipschitz.assumption(), lam)
        if self.bias == "paper":
            note = (
                "Thm. 2 of the source rests on Lemma 1 (||Theta|| <= L_x), which the "
                "fitted Theta can violate; see docs/methods/ajeleye2023.md."
            )
            if not self.centre_samples:
                note += (
                    " The samples are not the sub-cell centres: the source does not cover "
                    "this case, and its growth-bound inequality (3) can fail (counterexample "
                    "on that page), so this guarantee is unproven."
                )
            return Guarantee(
                claim,
                assumptions,
                sources=(SOURCE, FRR_SOURCE),
                status=None if self.centre_samples else "new_unproven",
                note=note,
                data=self.data_basis,
            )
        return Guarantee(
            claim,
            assumptions,
            sources=(),
            status="new_unproven",
            results=("R-0027",),
            note=(
                "Bias of ajeleye2023datadriven Eq. (14) replaced by a Theta-dependent "
                "bound that does not need its Lemma 1: new, unproven (R-0027; proof "
                "reviewed, not published). See docs/methods/ajeleye2023.md."
            ),
            data=self.data_basis,
        )


def growth_bound_samples(simulate, X: RectangularPartition, inputs, k: int, rng=None):
    """The data of paper Alg. 1, cell by cell: yields ``(q, pts, centre, p, succ, c)``.

    For each cell ``q`` of ``X`` (in flat order), ``pts`` are its k^n sub-cell points
    (:func:`subcell_points` with ``rng``), and for each input ``p`` (in order) ``succ`` are
    their observed successors ``simulate(pts, u_p)`` and ``c`` that of the cell centre.
    :func:`build_growth_bound_abstraction` consumes exactly this sequence, so another method
    that calls it with the same ``simulate`` state and ``rng`` sees the same data.
    """
    U = inputs if isinstance(inputs, FinitePointPartition) else FinitePointPartition(inputs)
    for q in range(X.n_cells):
        cl, ch = X.cell_boxes([q])
        lo, hi = cl[0], ch[0]
        center = (lo + hi) / 2.0
        pts = subcell_points(lo, hi, k, rng)
        for p in range(U.n_cells):
            u = U.points[p]
            succ = np.asarray(simulate(pts, u), float)
            c = np.asarray(simulate(center[None], u), float)[0]
            yield q, pts, center, p, succ, c


def growth_bound_sampling(X, k: int, random: bool, w_bar=None, period=None, source=""):
    """The :class:`ddma.core.Sampling` record of the points of :func:`growth_bound_samples`:
    for each cell of ``X`` its k^n sub-cell points (one representative point per sub-cell,
    ajeleye2023datadriven, Sec. III-C, Alg. 1), one set per cell shared by all inputs (a
    choice of ddma), with their simulated successors (scheme ``"designed"`` for the
    sub-cell centres, ddma's default, ``"stratified"`` for one uniform point per sub-cell
    when ``random``). The
    disturbance is the simulator's own signal: its support ``[-w_bar, w_bar]`` when given,
    its law unknown to the method. The cell centres' successors (also simulated) are kept
    by the builders as their centre successors, not in this record."""
    from ..core import Box, PerCellLaw, Sampling, Uncertainty

    n = X.ndim
    placement = "stratified" if random else "centres"
    law = PerCellLaw(X, placement, int(k) ** n, k=int(k), per_input=False)
    dist = None
    if w_bar is not None:
        wb = np.broadcast_to(np.asarray(w_bar, float), (n,))
        dist = Uncertainty(support=Box(-wb, wb))
    return Sampling(
        "stratified" if random else "designed",
        laws={"x_per_cell": law},
        disturbance=dist,
        period=period,
        source=source or "ddma.methods.growth_bound.growth_bound_samples",
        note="the simulator's disturbance signal is not seen by the method (its law is "
        "unknown); successors of the cell centres are simulated too",
    )


def _draws_data(parts, sampling):
    """A :class:`ddma.core.TransitionData` of the collected ``(points, input, successors)``
    blocks (None when nothing was drawn)."""
    from ..core import TransitionData

    if not parts:
        return None
    xs = np.vstack([a for a, _, _ in parts])
    us = np.vstack([np.broadcast_to(u, (len(a), np.size(u))) for a, u, _ in parts])
    ys = np.vstack([c for _, _, c in parts])
    return TransitionData(xs, us, ys, sampling=sampling)


def _fit_many(args):
    """Worker of :func:`build_growth_bound_abstraction`: fits a list of pairs."""
    jobs, w_bar, tau, theta_max, solver = args
    return [
        fit_growth_matrix(pts, succ, w_bar, tau, varrho, d_corr, theta_max, solver)
        for pts, succ, varrho, d_corr in jobs
    ]


def build_growth_bound_abstraction(
    simulate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X: RectangularPartition,
    inputs,
    w_bar,
    tau: float,
    lipschitz: LipschitzBounds,
    k: int,
    bias: str = "corrected",
    rng: np.random.Generator | None = None,
    theta_max: float = 1e6,
    domain=None,
    workers: int = 1,
    system=None,
    solver: str = "simplex",
    keep_draws: bool = False,
    record_data: bool = True,
) -> GrowthBoundAbstraction:
    """Build the abstraction of paper Alg. 1 on a given uniform grid.

    ``simulate(x, u)``: one observed sampled successor xi(x, u, w) (any unknown
    disturbance signal in W), for x of shape (m, n) and one input u; returns (m, n). ``X``:
    uniform state partition (the grid of eta_x), or a :class:`ddma.ClippedGrid` (a centred
    grid cut to the state set: the cells on its faces are smaller, and each cell's scenario
    program, bias and growth bound use its own widths, final pass FP-5). ``inputs``: the
    abstract inputs, (p, m).
    ``k``: sub-cells per axis, so N = k^n samples per cell and input. ``rng``: draw each
    sample uniformly in its sub-cell (else sub-cell centres). Grid optimisation (paper
    Eq. (16)) is done before, by :func:`optimise_grid`.

    ``domain`` (optional ``(lo, hi)``): a pair is enabled only when its reach box lies in
    this box and in the box of the grid (default: the box of the grid). Pass the state set
    when the grid sticks out of it (cell centres on its bounds). ``workers > 1`` solves the
    scenario programs in that many processes (same result; the data are drawn in this
    process, in the order of :func:`growth_bound_samples`). ``system``: the concrete
    (sampled, discrete-time) system record, the concrete side of
    :meth:`GridAbstraction.as_abstraction`; the data still come from ``simulate``.
    ``solver``: of the scenario programs, see :func:`fit_growth_matrix`.

    The result records how the data were drawn (``sampling``,
    :func:`growth_bound_sampling`); ``keep_draws=True`` also keeps the drawn transitions
    (``draws``, a :class:`ddma.core.TransitionData`; memory |Q| |P| k^n rows).
    ``record_data`` (default True): keep one 64-bit fingerprint per drawn transition
    (``data_basis``, CR-11: 8 bytes per draw), so :func:`ddma.core.after_update` can judge
    the abstraction after new data; False records nothing (then its results are
    recomputed after new data).
    """
    from .. import ClippedGrid
    from .symbolic import _box, _check_system, _half_width_patterns, _with_record

    _check_system(system)
    if bias not in BIASES:
        raise ValueError(f"bias must be one of {BIASES}")
    U = inputs if isinstance(inputs, FinitePointPartition) else FinitePointPartition(inputs)
    w_bar = np.atleast_1d(np.asarray(w_bar, float))
    n = X.ndim
    if not (all(X._uniform) or isinstance(X, ClippedGrid)):
        raise ValueError("X must be a uniform partition or a ddma.ClippedGrid")
    widths = X.lattice()[1]
    # cell widths: the lattice's, or per clipped face (pattern 0 = a whole lattice cell)
    half_pat, pat = _half_width_patterns(X, widths)
    setups = [_bias_setup(2.0 * h, k, rng is not None, bias, lipschitz, w_bar) for h in half_pat]

    shape = X.shape
    n_cells, n_u = int(np.prod(shape)), U.n_cells
    theta = np.zeros((n_cells, n_u, n, n))
    reach = np.zeros((n_cells, n_u, n))
    succ = np.zeros((n_cells, n_u, n))
    enabled = np.zeros((n_cells, n_u), bool)
    first = np.zeros((n_cells, n_u, n), np.intp)
    last = np.zeros((n_cells, n_u, n), np.intp)
    lo_all = np.array([e[0] for e in X.edges])
    hi_all = np.array([e[-1] for e in X.edges])
    if domain is None:
        d_lo, d_hi = lo_all, hi_all
    else:
        # a reach box must also lie in the grid, else its cells are not known
        d_lo = np.maximum(np.asarray(domain[0], float), lo_all)
        d_hi = np.minimum(np.asarray(domain[1], float), hi_all)
    if solver not in FIT_SOLVERS:
        raise ValueError(f"solver must be one of {FIT_SOLVERS}")
    fit_args = (w_bar, tau, theta_max, solver)

    def setup(q):  # (varrho, d) of cell q's scenario program
        return setups[0 if pat is None else pat[q]]

    def finish(q, p, th, c):
        rr = growth_bound(th, half_pat[0 if pat is None else pat[q]], w_bar, tau)
        theta[q, p], reach[q, p], succ[q, p] = th, rr, c
        blo, bhi = c - rr, c + rr
        if np.all(blo >= d_lo) and np.all(bhi <= d_hi):
            enabled[q, p] = True
            # widen by a relative tolerance so rounding can only add cells
            tol = 1e-9 * widths
            first[q, p] = X.locate(np.clip(blo - tol, lo_all, hi_all)[None])[0]
            last[q, p] = X.locate(np.clip(bhi + tol, lo_all, hi_all)[None])[0]

    samples = growth_bound_samples(simulate, X, U, k, rng)
    sampling = growth_bound_sampling(
        X, k, rng is not None, w_bar, float(tau),
        source="ddma.methods.growth_bound.build_growth_bound_abstraction",
    )  # fmt: skip
    kept, fps = [], []
    if record_data:
        samples = _fingerprinting(samples, fps, U)
    if keep_draws:
        samples = _keeping(samples, kept, U)
    if int(workers) <= 1:
        for q, pts, _, p, xs, c in samples:
            varrho, d_corr = setup(q)
            finish(
                q, p, fit_growth_matrix(pts, xs, w_bar, tau, varrho, d_corr, theta_max, solver), c
            )
    else:
        import concurrent.futures as cf
        import multiprocessing as mp

        from ..threads import init_worker_threads

        chunk = 64  # pairs per task
        # "spawn": a forked child of a multi-threaded process can deadlock; one thread per
        # worker (BLAS, OpenMP): the workers already use the cores, more threads only fight
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(
            int(workers), mp_context=ctx, initializer=init_worker_threads, initargs=(1,)
        ) as pool:
            pending = []

            def drain(block):
                for fut, keys in pending[:block]:
                    for (q, p, c), th in zip(keys, fut.result()):
                        finish(q, p, th, c)
                del pending[:block]

            jobs, keys = [], []
            for q, pts, _, p, xs, c in samples:
                jobs.append((pts, xs, *setup(q)))
                keys.append((q, p, c))
                if len(jobs) == chunk:
                    pending.append((pool.submit(_fit_many, (jobs, *fit_args)), keys))
                    jobs, keys = [], []
                    if len(pending) > 8 * int(workers):  # bound the memory in flight
                        drain(len(pending) - 4 * int(workers))
            if jobs:
                pending.append((pool.submit(_fit_many, (jobs, *fit_args)), keys))
            drain(len(pending))
    out = GrowthBoundAbstraction(
        X=X,
        U=U,
        tau=float(tau),
        w_bar=w_bar,
        lipschitz=lipschitz,
        bias=bias,
        theta=theta,
        reach=reach,
        center_succ=succ,
        enabled=enabled,
        first=first,
        last=last,
        n_samples=k**n,
        centre_samples=rng is None,
    )
    out.domain = _box(d_lo, d_hi)
    out.sampling = sampling
    out._data_fp = _union_fp(fps) if record_data else None
    if keep_draws:
        out.draws = _draws_data(kept, sampling)
    return _with_record(out, system, None)


def _fingerprinting(samples, fps, U):
    """Pass the tuples of :func:`growth_bound_samples` through, adding the fingerprints of
    the drawn transitions ``(point, input, successor)`` to ``fps`` (CR-11)."""
    from ..core.bound.updates import fingerprint_rows

    for t in samples:
        _q, pts, _c, p, succ, _cs = t
        fps.append(np.unique(fingerprint_rows(_transition_rows(pts, U.points[p], succ))))
        yield t


def _transition_rows(pts, u, succ) -> np.ndarray:
    """Rows ``[x, u, x']`` of one block of draws (the input repeated)."""
    pts = np.atleast_2d(pts)
    u = np.broadcast_to(np.asarray(u, float).ravel(), (len(pts), np.size(u)))
    return np.hstack([pts, u, np.atleast_2d(succ)])


def _union_fp(fps) -> np.ndarray:
    """The distinct fingerprints of a list of fingerprint arrays."""
    return np.unique(np.concatenate(fps)) if fps else np.zeros(0, np.uint64)


def sampled_data_basis(abstraction, note: str):
    """The :class:`ddma.core.DataBasis` of an abstraction fitted on its drawn transitions
    (fingerprints in ``abstraction._data_fp``), with response ``"changes"``: a matrix fitted
    to the draws is not a map that only shrinks with more draws, so the abstraction is
    recomputed after new data. None when the draws were not recorded."""
    from ..core.bound.updates import DataBasis

    fp = getattr(abstraction, "_data_fp", None)
    if fp is None:
        return None
    cached = abstraction.__dict__.get("_data_basis")
    if cached is not None and cached[0] is fp:
        return cached[1]
    sampling = getattr(abstraction, "sampling", None)
    scheme = "unknown" if sampling is None else sampling.scheme
    basis = DataBasis(fp, "changes", scheme=scheme, note=note)
    abstraction.__dict__["_data_basis"] = (fp, basis)
    return basis


def _keeping(samples, kept, U):
    """Pass the tuples of :func:`growth_bound_samples` through, keeping their points, the
    input point and the successors."""
    for t in samples:
        _q, pts, _c, p, succ, _cs = t
        kept.append((pts, U.points[p], succ))
        yield t


class GrowthBoundController(Controller):
    """Maximal safety controller of a :class:`GrowthBoundAbstraction`, refined to the
    sampled system through the cells (see :func:`safety_controller`)."""

    @property
    def guarantee(self) -> Guarantee:
        """The closed loop of the sampled system with the refined controller stays in the
        safe cells from every state of the domain: Tabuada 2009, Thm. 6.6 (the maximal
        fixed point solves the abstract safety game) and Reissig et al. 2017, Thm. VI.3 (a
        controller of the abstraction composed with the quantizer x -> cell of x solves
        the concrete problem when the relation is a feedback refinement relation and the
        abstract specification is associated with the concrete one; staying in cells
        inside the safe set implies staying in the safe set [elementary]). Depends on the
        abstraction's guarantee."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(SAFETY_SOURCE, REFINE_SOURCE),
            depends_on=(self.abstraction.guarantee,),
            note=(
                "static controller: any allowed input point of the cell of x; the safe cells "
                "lie inside the safe set, so the abstract specification is associated with "
                "the concrete one (Reissig et al. 2017, Def. VI.2) [elementary]. The relation "
                "is defined on X only; a pair whose reach box leaves X is disabled, which "
                "plays the role of the overflow symbols of Reissig et al. 2017, Def. VIII.3 "
                "(iv), and the successors of enabled pairs stay in X by the growth bound, so "
                "the refined loop never leaves X and C o Q is well defined on it [elementary]"
            ),
        )


def safety_controller(abstraction: GrowthBoundAbstraction, safe_lo, safe_hi):
    """Maximal safety controller of ``abstraction`` for the box [safe_lo, safe_hi]: the safe
    cells are those inside the box, and the greatest fixed point of the safety operator over
    them (Tabuada 2009, Thm. 6.6) is computed by :func:`ddma.safety`. Returns a
    :class:`GrowthBoundController` (a :class:`ddma.Controller` whose guarantee rests on the
    feedback refinement relation of the abstraction)."""
    ctrl = safety(abstraction, abstraction.cells_inside(safe_lo, safe_hi))
    return GrowthBoundController(ctrl.abstraction, ctrl.allowed, ctrl.domain)


# ----------------------------------------------------------------------------- grid optimisation


def grid_coefficients(theta, w_bar, tau: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(A, p)`` of the expected successor count of paper Eq. (16), one per fitted matrix.

    ``theta``: fitted matrices :math:`\\vartheta_1^j` ((n, n) or (..., n, n), e.g. the
    ``theta`` of a :class:`GrowthBoundAbstraction`). The paper's summand is

    .. math:: E_j(e^\\alpha) = \\prod_{i=1}^n \\Big[2\\vartheta_1^j \\bar w \\tau
       + \\sum_{l=1}^n (I_n + \\vartheta_1^j)_{i,l} e^{\\alpha_l}\\Big]_i e^{-\\alpha_i},

    which is the count :math:`E` of [weber2017optimized], eq. (2), with
    :math:`A = I + \\vartheta_1^j` and :math:`p = 2 \\vartheta_1^j \\bar w \\tau`
    (read with the index :math:`i` on the bracket, which the printed formula leaves off the
    first term). It is the predicted count for the reach box
    :math:`c \\oplus [-\\chi(r), \\chi(r)]`, :math:`\\chi(r) = \\vartheta_1 (r + \\bar w
    \\tau)`, of a cell with *side* :math:`\\eta = e^\\alpha` and :math:`r = \\eta / 2`, so
    Eq. (16) agrees with ddma's reading of :math:`\\eta_x` as the cell side (under the
    half-width reading it would have :math:`p = \\vartheta_1 \\bar w \\tau`, derived
    here). The same coefficients serve both biases: the reach box has this form for each.
    """
    th = np.asarray(theta, float)
    if th.ndim < 2 or th.shape[-1] != th.shape[-2]:
        raise ValueError(f"theta must be (..., n, n), got shape {th.shape}")
    n = th.shape[-1]
    th = th.reshape(-1, n, n)
    if np.any(th < 0):
        raise ValueError("the fitted matrices must be non-negative")
    lam = np.broadcast_to(np.asarray(w_bar, float), (n,))
    return [(np.eye(n) + t, 2.0 * t @ lam * float(tau)) for t in th]


def optimal_grid(theta, w_bar, tau: float, volume: float, *, lower=None, upper=None, weights=None):
    """Cell widths of cell volume ``volume`` minimising the expected number of transitions
    of paper Eq. (16), :math:`\\sum_j E_j(\\eta)` subject to :math:`\\prod_i \\eta_i =`
    ``volume`` (in the paper's variables :math:`\\alpha = \\log \\eta`,
    :math:`\\sum_l \\alpha_l = \\varsigma`), with optional width bounds.

    Coefficients from :func:`grid_coefficients`; solved by
    :func:`ddma.methods.cell_shape.optimal_cell_widths` (the optimisation of [weber2017optimized],
    eq. (23); the solver is ddma's). Returns its :class:`ddma.methods.cell_shape.CellShape`;
    ``unique`` is True when some :math:`I + \\vartheta_1^j` (equivalently
    :math:`\\vartheta_1^j`, only the off-diagonal pattern counts) or its bordered matrix is
    irreducible (Weber et al., Thm. V.1; the bordered matrix is irreducible whenever
    :math:`p > 0`, which program (13) forces for a positive bias, so the flag is then always
    True: new, elementary): this contains paper Thm. 3 (unique optimiser when some
    :math:`\\vartheta_1^j` is irreducible; its proof is omitted there and refers to
    [weber2017optimized], Thm. V.4,
    whose argument, Thm. V.1 applied to one summand, covers it).
    """
    from .cell_shape import optimal_cell_widths

    return optimal_cell_widths(
        grid_coefficients(theta, w_bar, tau), volume, lower=lower, upper=upper, weights=weights
    )


@dataclass
class GridChoice:
    """Result of :func:`optimise_grid`.

    - ``shape``: the :class:`ddma.methods.cell_shape.CellShape` (``widths`` = :math:`\\eta_x^*`).
    - ``cells``: whole cell counts per axis on the box (``None`` without a box).
    - ``theta``: the matrices fitted on the initial grid, (m, n, n), and ``pairs`` their
      ``(cell, input)`` indices (m, 2).
    - ``initial_widths``: the cell widths of the initial grid.
    - ``scale``: number of pairs each fitted pair stands for (1 when every pair was fitted).
    - ``coefficients``: the ``(A, p)`` of :func:`grid_coefficients` for ``theta``.
    """

    shape: Any
    cells: np.ndarray | None
    theta: np.ndarray
    pairs: np.ndarray
    initial_widths: np.ndarray
    scale: float
    coefficients: list = field(default_factory=list, repr=False)

    @property
    def widths(self) -> np.ndarray:
        """The optimised cell widths."""
        return self.shape.widths

    def predicted(self, eta=None, n_pairs=None) -> float:
        """Expected number of transitions, paper Eq. (16): the sum of :math:`E_j(\\eta)` over
        ``n_pairs`` (cell, input) pairs (default: those of the initial grid), estimated by the
        scaled sum over the fitted pairs; ``eta`` defaults to the optimised widths. Pass the
        new grid's pair count when its number of cells differs (another volume, rounding).
        Disabled pairs are counted too (as in the paper)."""
        from .cell_shape import predicted_transitions

        eta = self.widths if eta is None else np.asarray(eta, float)
        scale = self.scale if n_pairs is None else float(n_pairs) / len(self.theta)
        return float(predicted_transitions(eta, self.coefficients, scale))

    def theorem3(self) -> int:
        """Number of fitted matrices that are irreducible, the condition of paper Thm. 3
        (``shape.unique`` also accepts Weber et al.'s bordered matrix, which is irreducible
        whenever every :math:`p_i > 0`, as program (13) forces for a positive bias)."""
        from .cell_shape import is_irreducible

        return int(sum(is_irreducible(t) for t in self.theta))

    @property
    def sources(self):
        """Citations of the method."""
        return (GRID_SOURCE, GRID_WEBER_SOURCE)


def optimise_grid(
    simulate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X0: RectangularPartition,
    inputs,
    w_bar,
    tau: float,
    lipschitz: LipschitzBounds,
    k: int,
    bias: str = "corrected",
    rng: np.random.Generator | None = None,
    pairs: int | None = None,
    pair_rng: np.random.Generator | None = None,
    volume: float | None = None,
    lower=None,
    upper=None,
    box=None,
    theta_max: float = 1e6,
    solver: str = "simplex",
) -> GridChoice:
    """The grid optimisation of paper Sec. III-D: fit :math:`\\vartheta_1^j` by program (13)
    for the (cell, input) pairs of an initial uniform grid ``X0``, then solve Eq. (16) for
    the widths of the same cell volume (or ``volume``) with :func:`optimal_grid`.

    ``simulate``, ``inputs``, ``w_bar``, ``tau``, ``lipschitz``, ``k``, ``bias``, ``rng``
    ``theta_max`` and ``solver`` as in :func:`build_growth_bound_abstraction` (the same data
    per pair).
    ``pairs``: fit only this many pairs, drawn uniformly without replacement with
    ``pair_rng`` (**ddma's addition, new**: the paper fits every pair; the sum of Eq. (16)
    is then estimated by the scaled sum over the drawn pairs, which leaves the minimiser of
    the sample sum; useful because each pair costs one program with :math:`N(N+1)/2`
    constraints per row). ``lower``, ``upper``: width bounds. ``box`` (optional
    ``(lo, hi)``): also round the widths to whole cell counts on that box
    (:func:`ddma.methods.cell_shape.cells_for_widths`, ddma's rule).

    The matrices are fitted on the initial grid and held fixed while the widths change, as
    in the paper; on the new grid the program (13) is solved again (its data and bias depend
    on the cell size), so the predicted count is a heuristic, not a guarantee. The grid
    does not touch soundness.
    """
    from .. import ClippedGrid
    from .cell_shape import cells_for_widths
    from .symbolic import _half_width_patterns

    if bias not in BIASES:
        raise ValueError(f"bias must be one of {BIASES}")
    if not (all(X0._uniform) or isinstance(X0, ClippedGrid)):
        raise ValueError("X0 must be a uniform partition or a ddma.ClippedGrid")
    U = inputs if isinstance(inputs, FinitePointPartition) else FinitePointPartition(inputs)
    w_bar = np.atleast_1d(np.asarray(w_bar, float))
    widths = X0.lattice()[1]  # the cell widths (of the lattice, before clipping)
    half_pat, pat = _half_width_patterns(X0, widths)
    setups = [_bias_setup(2.0 * h, k, rng is not None, bias, lipschitz, w_bar) for h in half_pat]
    total = X0.n_cells * U.n_cells
    if pairs is None or int(pairs) >= total:
        chosen = np.arange(total)
    else:
        if int(pairs) < 1:
            raise ValueError("pairs must be at least 1")
        gen = pair_rng if pair_rng is not None else np.random.default_rng()
        chosen = np.sort(gen.choice(total, int(pairs), replace=False))
    qs, ps = np.divmod(chosen, U.n_cells)
    thetas = []
    for q, p in zip(qs, ps):
        cl, ch = X0.cell_boxes([int(q)])
        pts = subcell_points(cl[0], ch[0], k, rng)
        succ = np.asarray(simulate(pts, U.points[p]), float)
        varrho, d_corr = setups[0 if pat is None else pat[int(q)]]
        thetas.append(fit_growth_matrix(pts, succ, w_bar, tau, varrho, d_corr, theta_max, solver))
    theta = np.array(thetas)
    vol = float(np.prod(widths)) if volume is None else float(volume)
    shape = optimal_grid(theta, w_bar, tau, vol, lower=lower, upper=upper)
    coefs = grid_coefficients(theta, w_bar, tau)
    cells = None
    if box is not None:
        cells = cells_for_widths(box[0], box[1], shape.widths, coefs)
    out = GridChoice(
        shape=shape,
        cells=cells,
        theta=theta,
        pairs=np.stack([qs, ps], 1),
        initial_widths=widths,
        scale=total / len(chosen),
        coefficients=coefs,
    )
    return out
