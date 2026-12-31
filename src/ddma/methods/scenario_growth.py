"""Scenario growth bounds and finite abstractions with a confidence level (Kazemi et al. 2024).

Method of Kazemi, Majumdar, Salamati, Soudjani and Wooding (Nonlinear Analysis: Hybrid
Systems 52, 2024, ``kazemi2024datadriven``; read in the arXiv version 2206.08069), Sec. IV,
Alg. 1 and Alg. 2. The concrete system is

    dx/dt = f(x, u) + w,   w in W = [-w_bar, w_bar] constant over each sampling period tau,

with f unknown. phi(x, u, w) is the state at time tau. For each state cell X_q (centre x_q,
half-widths r) and abstract input u, a growth bound (paper Def. IV.1, Eq. (7))

    |phi(x, u, w) - phi(x_q, u, 0)| <= kappa(|x - x_q|) = Theta |x - x_q| + vartheta

for all x in X_q and w in W is fitted by a scenario program (paper Eq. (12)) from N
trajectories with (x, w) drawn i.i.d. uniformly on X_q x W, plus the nominal trajectory
phi(x_q, u, 0). The constraints are tightened by a margin gamma, so that the scenario
solution satisfies the robust program (paper Eq. (11)) with confidence 1 - beta (paper
Thm. 1 and Thm. 3, built on Mohajerin Esfahani et al. 2015, Lemma 3.2, Prop. 3.8, and Campi
and Garatti 2008, Thm. 1). The abstraction has a transition from q to every cell met by
the box phi(x_q, u, 0) (+) [-lambda, lambda], lambda = Theta r + vartheta (paper Alg. 1), and
with confidence 1 - beta overall (paper Cor. 1, union bound over the pairs) the cells are
related to the sampled system by a feedback refinement relation (Reissig et al. 2017).

The margin needs the Lipschitz constant L_phi of phi with respect to (x, w) in the infinity
norm (paper Eq. (15)), which the paper estimates by extreme value theory (paper Alg. 2,
:func:`estimate_flow_lipschitz`). An estimated constant is not certified, so the guarantee
is then conditional (no overall confidence number).

Notation: ddma writes zeta for the paper's violation level epsilon (Concepts page), Theta
and vartheta for the paper's theta_1 and theta_2.

Two variants (``kind``):

- ``"paper"``: the printed formulas. Margin gamma = 2 L_phi g^{-1}(zeta) (paper Eq. (13)),
  reach radius kappa(r) + gamma (paper Alg. 1, line 14), no bound on Theta. The proof of
  Thm. 3 bounds ||Theta|| by L_phi, which the program does not enforce (see
  ``docs/methods/kazemi2024.md``).
- ``"corrected"`` (default): the row sums of Theta are bounded by a cap s, the margin uses
  the Lipschitz constant L_phi + s of the constraint function, and the reach radius is
  kappa(r) (Thm. 1 already makes kappa a growth bound; the paper adds gamma twice). The
  default s = 0 fixes Theta = 0: the program then has n decision variables and returns the
  smallest constant bound vartheta = kappa(r), which is all Alg. 1 uses. New, reviewed
  (R-0028: a written proof, checked by an independent review, not published; see the
  docs page). For s > 0 the proof needs a unique optimiser, which holds when every
  cell half-width is below 1.

In the paper variant the number of samples is N(zeta, beta / (|Q| |P|), q) (paper Eq. (6),
Alg. 1 line 4) with q the number of decision variables as in Thm. 1 (n^2 + n). The corrected
variant takes the least N for which the smaller of that count (q = n when s = 0) and the
row-by-row count (:func:`pair_failure_bound`; R-0028) is at most beta / (|Q| |P|); for
s = 0 that is N = ceil(ln(n |Q| |P| / beta) / -ln(1 - zeta)) in practice. In both, the
sample space has dimension n plus the number of non-zero entries of w_bar (paper
Remark 4), and g is the corner-ball probability of the uniform law on X_q x W.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable

import numpy as np

from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.system.timedomain import DiscreteTime
from .symbolic import GridAbstraction

__all__ = [
    "KINDS",
    "FlowLipschitz",
    "binomial_tail",
    "scenario_sample_size",
    "scenario_violation_confidence",
    "pair_failure_bound",
    "pair_sample_size",
    "pair_violation_level",
    "sample_dimension",
    "ball_radius_for_probability",
    "scenario_margin",
    "sample_cell",
    "fit_scenario_growth",
    "estimate_flow_lipschitz",
    "ScenarioGrowthAbstraction",
    "build_scenario_abstraction",
    "scenario_sampling",
]

KINDS = ("corrected", "paper")
SOURCE = Citation("kazemi2024datadriven", "Sec. IV, Thm. 3, Cor. 1, Alg. 1, Eqs. (6), (12), (13)")
SCENARIO_SOURCE = Citation(
    "mohajerinesfahani2015performance", "Thm. 2.2, Lemma 3.2, Prop. 3.8 (paper Thm. 1)"
)
CG_SOURCE = Citation("campi2008exact", "Thm. 1")
FRR_SOURCE = Citation("reissig2017feedback", "Def. V.2 (checked directly for the box construction)")


@dataclass(frozen=True)
class FlowLipschitz:
    """Lipschitz constant of the sampled flow with respect to (x, w) (paper Eq. (15)).

    ``L``: ||phi(x, u, w) - phi(x', u, w')||_inf <= L ||(x, w) - (x', w')||_inf for x, x'
    in a cell and w, w' in W. ``origin``: ``"given"`` or ``"estimated"`` (paper Alg. 2);
    ``certified`` defaults to False for estimated constants, True for given ones.
    """

    L: float
    origin: str = "given"
    certified: bool | None = None

    def __post_init__(self):
        if self.origin not in ("given", "estimated"):
            raise ValueError("origin must be 'given' or 'estimated'")
        if self.certified is None:
            object.__setattr__(self, "certified", self.origin != "estimated")
        if not self.L >= 0:
            raise ValueError("the Lipschitz constant must be non-negative")

    def assumption(self) -> Assumption:
        """The assumption a guarantee built from this constant rests on."""
        return Assumption(
            name="flow_lipschitz_joint",
            statement="||phi(x,u,w) - phi(x',u,w')||_inf <= L ||(x,w) - (x',w')||_inf",
            origin=self.origin,
            parameters={"L": float(self.L)},
            certified=self.certified,
            source=Citation("kazemi2024datadriven", "Eq. (15), Sec. IV-C, Alg. 2"),
        )


def binomial_tail(n_samples: int, zeta: float, q: int) -> float:
    """sum_{i=0}^{q-1} C(N, i) zeta^i (1 - zeta)^(N - i) (Campi and Garatti 2008, Thm. 1).

    The probability, over N i.i.d. samples, that the solution of a convex scenario program
    with q decision variables violates the constraint with probability more than zeta.
    Computed in log space, so N in the millions is fine.
    """
    if not 0.0 < zeta < 1.0:
        raise ValueError("zeta must lie in (0, 1)")
    if q < 1 or n_samples < 0:
        raise ValueError("need q >= 1 and N >= 0")
    if n_samples < q:
        return 1.0
    lz, l1 = math.log(zeta), math.log1p(-zeta)
    terms = [
        math.lgamma(n_samples + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n_samples - i + 1)
        + i * lz
        + (n_samples - i) * l1
        for i in range(q)
    ]
    m = max(terms)
    return float(min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms)))


def scenario_sample_size(zeta: float, beta: float, q: int) -> int:
    """N(zeta, beta) of paper Eq. (6): the least N with :func:`binomial_tail` <= beta.

    From Campi and Garatti 2008, Thm. 1, as recalled in Mohajerin Esfahani et al. 2015,
    Eq. (3); q is the number of decision variables of the scenario program.
    """
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    hi = max(q, 1)
    while binomial_tail(hi, zeta, q) > beta:
        hi *= 2
    lo = q
    while lo < hi:
        mid = (lo + hi) // 2
        if binomial_tail(mid, zeta, q) <= beta:
            hi = mid
        else:
            lo = mid + 1
    return lo


def scenario_violation_confidence(n_samples: int, zeta: float, q: int) -> float:
    """1 - :func:`binomial_tail`: confidence that the scenario solution has violation <= zeta."""
    return 1.0 - binomial_tail(n_samples, zeta, q)


def pair_failure_bound(
    n_samples: int, zeta: float, n: int, kind: str = "corrected", row_sum_cap: float | None = 0.0
) -> float:
    """Bound on the probability that the growth bound of one (cell, input) pair fails.

    ``n``: state dimension. ``kind="paper"``: :func:`binomial_tail` with q = n^2 + n
    decision variables (Campi and Garatti 2008, Thm. 1; paper Thm. 1). ``kind="corrected"``
    (R-0028, new, reviewed): the smaller of the joint count (q = n when the row-sum cap s is
    0, else n^2 + n) and the row-by-row count, n times :func:`binomial_tail` with one
    variable per row when s = 0 (that is n (1 - zeta)^N) and n + 1 variables per row
    otherwise. The row count is valid because each row of the program can be treated alone.
    For s > 0 both counts need a unique optimiser (see the guarantee's note for cells with a
    half-width of 1 or more). ``row_sum_cap`` must be left at its default for the paper
    variant, which has no cap.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if n < 1 or n_samples < 0:
        raise ValueError("need a state dimension n >= 1 and n_samples >= 0")
    if kind == "paper":
        if row_sum_cap:
            raise ValueError("row_sum_cap applies to kind='corrected' only")
        return binomial_tail(n_samples, zeta, n * n + n)
    if row_sum_cap is None or float(row_sum_cap) < 0:
        raise ValueError("kind='corrected' needs a non-negative row_sum_cap")
    constant = float(row_sum_cap) == 0.0
    joint = binomial_tail(n_samples, zeta, n if constant else n * n + n)
    rows = n * binomial_tail(n_samples, zeta, 1 if constant else n + 1)
    return float(min(joint, rows))


def pair_sample_size(
    zeta: float, beta: float, n: int, kind: str = "corrected", row_sum_cap: float | None = 0.0
) -> int:
    """The least N with :func:`pair_failure_bound` at most ``beta`` (one pair's share).

    For ``kind="paper"`` this is :func:`scenario_sample_size` with q = n^2 + n. For
    ``kind="corrected"`` with cap 0 and the usual small ``beta`` it equals
    ceil(ln(n / beta) / -ln(1 - zeta)) (R-0028, new, reviewed).
    """
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    hi = 1
    while pair_failure_bound(hi, zeta, n, kind, row_sum_cap) > beta:
        hi *= 2
    lo = 1
    while lo < hi:  # the bound is non-increasing in N
        mid = (lo + hi) // 2
        if pair_failure_bound(mid, zeta, n, kind, row_sum_cap) <= beta:
            hi = mid
        else:
            lo = mid + 1
    return lo


def pair_violation_level(
    n_samples: int, beta: float, n: int, kind: str = "corrected", row_sum_cap: float | None = 0.0
) -> float:
    """The smallest zeta (up to 1e-12 relative, from above) that ``n_samples`` draws per pair
    support: :func:`pair_failure_bound` (N, zeta) <= beta. The inverse of
    :func:`pair_sample_size` in zeta, for a fixed number of samples; zeta depends on N only, not
    on the draws, so the confidence statement is the same."""
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    lo, hi = 0.0, 1.0 - 1e-12
    if pair_failure_bound(n_samples, hi, n, kind, row_sum_cap) > beta:
        raise ValueError(f"{n_samples} samples per pair support no violation level below 1")
    while hi - lo > 1e-12 * hi:
        mid = (lo + hi) / 2
        if pair_failure_bound(n_samples, mid, n, kind, row_sum_cap) <= beta:
            hi = mid
        else:
            lo = mid
    return hi


def sample_dimension(n: int, w_bar) -> int:
    """Dimension of the sample space X_q x W: n plus the non-zero entries of w_bar.

    Paper Remark 4: disturbance components that are identically zero do not count (the
    uniform law has no density on them).
    """
    w_bar = np.atleast_1d(np.asarray(w_bar, float))
    return int(n + np.count_nonzero(w_bar > 0))


def _check_w_bar(w_bar) -> None:
    if np.any(np.asarray(w_bar, float) < 0):
        raise ValueError("w_bar must be non-negative (W = [-w_bar, w_bar])")


def _positive_half_widths(r, w_bar) -> np.ndarray:
    a = np.concatenate([np.atleast_1d(np.asarray(r, float)), np.atleast_1d(w_bar)])
    return a[a > 0]


def ball_radius_for_probability(prob: float, half_widths, kind: str = "corrected") -> float:
    """Radius rho with P(B_rho(d)) >= prob for every d, under the uniform law on a box.

    ``half_widths``: half-widths a_i > 0 of the box (zero entries are dropped). For an
    infinity-norm ball centred at a corner of the box, the probability is the smallest,
    prod_i min(1, rho / (2 a_i)), so this lower bound g(rho) holds for every centre in the box.
    ``kind="paper"``: the closed form rho = 2 (prob prod_i a_i)^(1/D) (paper proof of
    Thm. 3, h(eps) = (eps/2)^D / prod a_i), equal to g^{-1} when rho <= 2 min a_i; a
    ``ValueError`` is raised when it is not (the closed form then overstates the
    probability). ``kind="corrected"``: g^{-1}(prob) for all prob in (0, 1].
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if not 0.0 < prob <= 1.0:
        raise ValueError("prob must lie in (0, 1]")
    a = np.asarray(half_widths, float)
    a = a[a > 0]
    if a.size == 0:
        return 0.0  # deterministic samples: every sample is the whole space
    D = a.size
    closed = 2.0 * math.exp((math.log(prob) + float(np.log(a).sum())) / D)
    if kind == "paper":
        if closed > 2.0 * a.min() * (1 + 1e-12):
            raise ValueError(
                "the closed form of the paper is not a valid radius here (it exceeds the "
                "smallest box width); use kind='corrected'"
            )
        return closed
    if closed <= 2.0 * a.min():
        return closed

    def g(rho):
        return float(np.prod(np.minimum(1.0, rho / (2.0 * a))))

    lo, hi = 0.0, 2.0 * float(a.max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) >= prob:
            hi = mid
        else:
            lo = mid
    return hi


def scenario_margin(
    L_phi: float,
    zeta: float,
    r,
    w_bar,
    kind: str = "corrected",
    row_sum_cap: float = 0.0,
) -> float:
    """The margin gamma = L_d g^{-1}(zeta) that tightens the scenario constraints.

    ``r``: half-widths of the cell, ``w_bar``: disturbance bound. ``kind="paper"``:
    L_d = 2 L_phi (paper Eq. (13), proof of Thm. 3). ``kind="corrected"``:
    L_d = L_phi + s, s = ``row_sum_cap`` (default 0), the Lipschitz constant in (x, w) of
    the constraint function when every row sum of Theta is at most s (new, reviewed (R-0028);
    docs page). Pass the same s to :func:`fit_scenario_growth`.
    """
    _check_w_bar(w_bar)
    r = np.atleast_1d(np.asarray(r, float))
    w_bar = np.atleast_1d(np.asarray(w_bar, float))
    a = _positive_half_widths(r, w_bar)
    rho = ball_radius_for_probability(zeta, a, kind)
    if kind == "paper":
        L_d = 2.0 * L_phi
    else:
        if row_sum_cap is None:
            raise ValueError("kind='corrected' needs a row_sum_cap (0 for a constant bound)")
        s = float(row_sum_cap)
        if s < 0:
            raise ValueError("row_sum_cap must be non-negative")
        L_d = L_phi + s
    return float(L_d * rho)


def sample_cell(lo, hi, w_bar, n_samples: int, rng: np.random.Generator):
    """N i.i.d. pairs (x, w), uniform on the cell [lo, hi] x [-w_bar, w_bar] (paper Alg. 1)."""
    _check_w_bar(w_bar)
    lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    w_bar = np.broadcast_to(np.asarray(w_bar, float), lo.shape)
    x = rng.uniform(lo, hi, (n_samples, lo.size))
    w = rng.uniform(-w_bar, w_bar, (n_samples, lo.size))
    return x, w


def fit_scenario_growth(
    X,
    Xp,
    x_center,
    x_nominal,
    gamma: float,
    row_sum_cap: float | None = 0.0,
    theta_max: float = 1e6,
):
    """Solve the scenario program of paper Eq. (12) for one cell and input.

    Minimise the sum of all entries of Theta and vartheta over 0 <= Theta, vartheta <=
    ``theta_max`` and row sums of Theta <= ``row_sum_cap`` (default 0, the same default as
    :func:`scenario_margin`; ``None``: no cap, the paper's variant) subject to

        |x'_k - x'_nom| + gamma <= Theta |x_k - x_q| + vartheta   for every sample k

    (the paper prints +theta_2 on the right of "<= 0"; the sign in its Eq. (14), used here,
    is the one that makes the program a growth-bound fit). Row i of (Theta, vartheta) appears
    only in row i of the constraints and of the objective, so the optimum is found as n
    linear programs with n + 1 variables each (HiGHS via SciPy). With ``row_sum_cap`` 0, or
    with a cap and every entry of |x_k - x_q| below 1, the optimiser is Theta = 0 and
    vartheta = max_k |x'_k - x'_nom| + gamma, computed directly (no solver tolerance; the
    proof of R-0028 needs this value exactly). Rows found by the solver are repaired afterwards
    (entries clipped at 0, row sum scaled down to the cap, vartheta raised) so that every
    constraint holds exactly as evaluated; the change is of the order of the solver's
    tolerance and only enlarges the bound. Returns
    (Theta, vartheta).
    """
    from scipy.optimize import linprog

    X, Xp = np.asarray(X, float), np.asarray(Xp, float)
    n = X.shape[1]
    A = np.hstack([np.abs(X - np.asarray(x_center, float)), np.ones((len(X), 1))])
    B = np.abs(Xp - np.asarray(x_nominal, float)) + gamma
    theta, offset = np.zeros((n, n)), np.zeros(n)
    if len(X) == 0:
        raise ValueError("the scenario program needs at least one sample")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError("samples, successors and gamma must be finite")
    if row_sum_cap is not None and (float(row_sum_cap) == 0.0 or A[:, :n].max() < 1.0):
        # Theta = 0 is optimal (and the only optimum): raising an entry of Theta by t costs
        # t and lowers vartheta by less than t when every |x_k - x_q| entry is below 1
        offset = B.max(axis=0)
        if np.any(offset > theta_max):
            raise ValueError("scenario program infeasible: the constant bound exceeds theta_max")
        return theta, offset
    A_cap = b_cap = None
    if row_sum_cap is not None:
        A_cap = np.concatenate([np.ones(n), [0.0]])[None]
        b_cap = [float(row_sum_cap)]
    for i in range(n):
        A_ub, b_ub = -A, -B[:, i]
        if A_cap is not None:
            A_ub, b_ub = np.vstack([A_ub, A_cap]), np.concatenate([b_ub, b_cap])
        res = linprog(
            np.ones(n + 1), A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, theta_max)] * (n + 1),
            method="highs",
        )  # fmt: skip
        if res.status != 0:
            raise ValueError(f"scenario program infeasible for row {i}: {res.message}")
        # repair: the solver meets the constraints only up to its tolerance, and the proof
        # (R-0028) needs them to hold; the repaired row can only be a larger bound
        th = np.clip(res.x[:n], 0.0, None)
        if row_sum_cap is not None:
            while th.sum() > float(row_sum_cap):
                th *= float(row_sum_cap) / th.sum() * float(np.nextafter(1.0, 0.0))
        of = max(float(res.x[n]), 0.0, float((B[:, i] - A[:, :n] @ th).max()))
        while np.any(A[:, :n] @ th + of < B[:, i]):
            of = float(np.nextafter(of, np.inf))
        theta[i], offset[i] = th, of
    return theta, offset


def estimate_flow_lipschitz(
    simulate: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    lo,
    hi,
    w_bar,
    u,
    delta: float,
    n: int = 100,
    m: int = 50,
    rng: np.random.Generator | None = None,
) -> FlowLipschitz:
    """Estimate L_phi for one input by extreme value theory (paper Alg. 2, Sec. IV-C).

    Draws m batches of n pairs (x, w), (x', w') uniformly with ||(x, w) - (x', w')||_inf
    <= ``delta`` (x, x' in [lo, hi], w, w' in W), takes the largest slope
    ||phi(x,u,w) - phi(x',u,w')|| / ||(x,w) - (x',w')|| of each batch, fits a reverse
    Weibull law to the m maxima and returns its location parameter (the upper end of its
    support; never below the largest observed slope), following Wood and Zhang 1996 and
    Weng et al. 2018 as cited by the paper. The second point of a pair is the first plus a
    uniform offset, clipped to the domain, so the pair law is only close to uniform near the
    boundary. The result is marked estimated and not certified.
    """
    from scipy.stats import weibull_max

    if not delta > 0:
        raise ValueError("delta must be positive")
    _check_w_bar(w_bar)
    rng = np.random.default_rng() if rng is None else rng
    lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    w_bar = np.broadcast_to(np.asarray(w_bar, float), lo.shape)
    dlo, dhi = np.concatenate([lo, -w_bar]), np.concatenate([hi, w_bar])
    k = lo.size
    u = np.atleast_1d(np.asarray(u, float))
    maxima = np.empty(m)
    for j in range(m):
        d1 = rng.uniform(dlo, dhi, (n, 2 * k))
        d2 = np.clip(d1 + rng.uniform(-delta, delta, d1.shape), dlo, dhi)
        y1 = np.asarray(simulate(d1[:, :k], u, d1[:, k:]), float)
        y2 = np.asarray(simulate(d2[:, :k], u, d2[:, k:]), float)
        den = np.abs(d1 - d2).max(1)
        ok = den > 0
        if not ok.any():
            raise ValueError("no pair with distinct points; increase delta or the domain")
        maxima[j] = (np.abs(y1 - y2).max(1)[ok] / den[ok]).max()
    if np.ptp(maxima) == 0:
        return FlowLipschitz(float(maxima.max()), origin="estimated")
    _, loc, _ = weibull_max.fit(maxima)
    return FlowLipschitz(float(max(loc, maxima.max())), origin="estimated")


@dataclass(eq=False)
class ScenarioGrowthAbstraction(GridAbstraction):
    """A finite abstraction from scenario growth bounds (paper Alg. 1), with a confidence: a
    :class:`ddma.methods.symbolic.GridAbstraction` with the fitted data and its own guarantee.

    Attributes match what :class:`ddma.core.GridFiniteSystem` reads: ``X``, ``U`` and per
    (cell, input) pair ``enabled``, ``first``, ``last`` (index box of successor cells). A pair
    whose reach box leaves the state box is disabled (the overflow convention of SCOTS).

    ``theta`` (cells, inputs, n, n) and ``offset`` (cells, inputs, n) hold the fitted
    Theta and vartheta, ``reach`` the reach radii, ``nominal_succ`` the nominal successors
    phi(x_q, u, 0). ``n_samples`` is N per pair, ``q`` the number of decision variables of the
    scenario program (N comes from :func:`pair_sample_size`, which for the corrected variant
    may use the row-by-row count instead), ``zeta`` the violation level, ``gamma`` the
    margin and ``beta`` the failure
    probability of the whole abstraction (union bound over the pairs, paper Cor. 1).
    """

    X: RectangularPartition
    U: FinitePointPartition
    tau: float
    w_bar: np.ndarray
    lipschitz: FlowLipschitz
    kind: str
    zeta: float
    beta: float
    gamma: float
    q: int
    n_samples: int
    row_sum_cap: float | None
    theta: np.ndarray
    offset: np.ndarray
    reach: np.ndarray
    nominal_succ: np.ndarray
    enabled: np.ndarray
    first: np.ndarray
    last: np.ndarray
    time: Any = None
    lazy: bool = False

    def __post_init__(self):
        if self.time is None:
            self.time = DiscreteTime(period=self.tau)

    method_name = "ddma.scenario_growth"

    def method_parameters(self) -> dict:
        """Plain parameters of the method for :meth:`as_abstraction`."""
        return {
            "cells": [int(k) for k in self.X.shape],
            "n_inputs": int(self.n_inputs),
            "tau": float(self.tau),
            "w_bar": self.w_bar.tolist(),
            "kind": self.kind,
            "zeta": float(self.zeta),
            "beta": float(self.beta),
            "n_samples": int(self.n_samples),
            "row_sum_cap": self.row_sum_cap,
        }

    @property
    def data_basis(self):
        """The drawn transitions the matrices were fitted on (:class:`ddma.core.DataBasis`,
        response ``"changes"``, CR-11); the nominal successors of the cell centres are not
        part of it. Carried by :attr:`guarantee`."""
        from .growth_bound import sampled_data_basis

        return sampled_data_basis(
            self, "N draws per pair (x, w); nominal centre successors not included"
        )

    @property
    def guarantee(self) -> Guarantee:
        """Feedback refinement from the sampled system to this abstraction, confidence 1 - beta.

        Conditional when the Lipschitz constant is estimated (then no overall confidence
        number). Published for ``kind="paper"`` as far as the source goes, with a note. For
        ``kind="corrected"`` it rests on ddma's own result R-0028 (new, reviewed: proof
        checked by an independent review, not published), so by the rule of the theory
        register the status stays ``"new_unproven"`` until publication.
        """
        dist = Assumption(
            name="disturbance_bounds",
            statement="w constant over each sampling period, w in [-w_bar, w_bar]",
            parameters={"w_bar": self.w_bar.tolist()},
        )
        sampling = Assumption(
            name="uniform_iid_samples",
            statement=(
                "the (x, w) of the N samples per pair are i.i.d. uniform on the cell x W, and "
                "the nominal successor phi(x_q, u, 0) is observed exactly"
            ),
            parameters={
                "N": int(self.n_samples),
                "zeta": float(self.zeta),
                "q": int(self.q),
                "pair_failure_bound": float(
                    pair_failure_bound(
                        self.n_samples, self.zeta, self.X.ndim, self.kind, self.row_sum_cap
                    )
                ),
            },
            source=Citation("kazemi2024datadriven", "Assumption 1, Sec. IV-B"),
        )
        claim = RelationHolds(self.relation)
        assumptions = (self.lipschitz.assumption(), dist, sampling)
        conf = max(0.0, 1.0 - self.beta)
        if self.kind == "paper":
            return Guarantee(
                claim,
                assumptions,
                confidence=conf,
                sources=(SOURCE, SCENARIO_SOURCE, CG_SOURCE, FRR_SOURCE),
                note=(
                    "Thm. 3 of the source bounds ||Theta|| by L_phi, which program (12) does "
                    "not enforce, so its proof does not cover the stated confidence; the "
                    "scenario theorem also assumes a unique optimiser. See "
                    "docs/methods/kazemi2024.md."
                ),
                data=self.data_basis,
            )
        note = (
            "Margin of kazemi2024datadriven Eq. (13) recomputed with the Lipschitz "
            "constant L_phi + s of the constraint function under row sums of Theta <= s, "
            "and the reach radius without the second gamma. New, reviewed (R-0028): a "
            "written proof checked by an independent review, not published; see "
            "docs/methods/kazemi2024.md."
        )
        if self.row_sum_cap and not self._small_cells():
            note += (
                " With s > 0 and a cell half-width of 1 or more the scenario program may have "
                "several optima and the solver's choice is not a tie-break rule of the "
                "sources, so the proof does not cover this setting (open)."
            )
        return Guarantee(
            claim,
            assumptions,
            confidence=conf,
            sources=(),
            status="new_unproven",
            note=note,
            results=("R-0028",),
            data=self.data_basis,
        )

    @cached_property
    def relation(self):
        """The feedback refinement relation R = {(x, q) : x in X_q} from the sampled system
        to the abstraction (concrete system on the left; abstract input p answered by the
        input point u_p; no output condition, Reissig et al. 2017, Def. V.2); one object per
        abstraction."""
        from ..core.relation.relations import CellInputs, CellMembership, Relation

        return Relation(
            "feedback_refinement",
            "concrete",
            None,
            witness=CellMembership(self.X),
            interface=CellInputs(self.U),
        )

    def _small_cells(self) -> bool:
        """Every cell half-width is below 1 (then the scenario optimiser is unique, R-0028)."""
        return all(float(np.max(np.diff(e))) / 2.0 < 1.0 - 1e-9 for e in self.X.edges)


def build_scenario_abstraction(
    simulate: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    X: RectangularPartition,
    inputs,
    w_bar,
    tau: float,
    lipschitz: FlowLipschitz,
    zeta: float,
    beta: float,
    kind: str = "corrected",
    rng: np.random.Generator | None = None,
    row_sum_cap: float | None = None,
    n_samples: int | None = None,
    theta_max: float = 1e6,
    domain=None,
    system=None,
    keep_draws: bool = False,
    record_data: bool = True,
) -> ScenarioGrowthAbstraction:
    """Build the abstraction of paper Alg. 1 on a uniform grid.

    ``simulate(x, u, w)``: the sampled successors phi(x, u, w) for x, w of shape (m, n) and
    one input u (w held constant over the period); called with w = 0 for the nominal
    successors. ``X``: uniform state partition, or a :class:`ddma.ClippedGrid` (a centred
    grid cut to the state set; each cell's margin and growth bound use its own half-widths,
    final pass FP-5), ``inputs``: abstract inputs (p, m).
    ``zeta``: violation level (paper epsilon); ``beta``: failure probability of the whole
    abstraction, split evenly over the |Q| |P| pairs (paper Alg. 1, line 4).
    ``n_samples``: fix N instead (beta is then recomputed from N by the union bound and
    may be 1, i.e. no guarantee). ``row_sum_cap`` (corrected only): bound s on the row sums
    of Theta, default 0 (constant bound). N is :func:`pair_sample_size` of
    beta / (|Q| |P|): for the corrected variant the row-by-row count usually decides (one
    variable per row for cap 0, n + 1 otherwise), not the joint number of decision variables.

    ``domain`` (optional ``(lo, hi)``): a pair is enabled only when its reach box lies in
    this box and in the box of the grid (default: the box of the grid); pass the state set
    when the grid sticks out of it (cell centres on its bounds). ``system``: the concrete
    (sampled, discrete-time) system record, the concrete side of
    :meth:`GridAbstraction.as_abstraction`; the data still come from ``simulate``.

    The result records how the data were drawn (``sampling``: scheme ``"per_cell"``, N
    i.i.d. points uniform on each cell, drawn again for every input, and w i.i.d. uniform
    on W, paper Alg. 1); ``keep_draws=True`` also keeps the drawn transitions (``draws``, a
    :class:`ddma.core.TransitionData`; memory |Q| |P| N rows). The nominal successors of
    the cell centres (w = 0) are kept as ``nominal_succ``.
    ``record_data`` (default True): keep one 64-bit fingerprint per drawn transition
    (``data_basis``, CR-11: 8 bytes per draw), so :func:`ddma.core.after_update` can judge
    the abstraction after new data; False records nothing (then its results are
    recomputed after new data).
    """
    from .. import ClippedGrid
    from .symbolic import _box, _check_system, _half_width_patterns, _with_record

    _check_system(system)
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if kind == "paper" and row_sum_cap is not None:
        raise ValueError("row_sum_cap applies to kind='corrected' only")
    if not (all(X._uniform) or isinstance(X, ClippedGrid)):
        raise ValueError("X must be a uniform partition or a ddma.ClippedGrid")
    rng = np.random.default_rng() if rng is None else rng
    U = inputs if isinstance(inputs, FinitePointPartition) else FinitePointPartition(inputs)
    n = X.ndim
    _check_w_bar(w_bar)
    w_bar = np.broadcast_to(np.asarray(w_bar, float), (n,)).copy()
    widths = X.lattice()[1]
    # half-widths: the lattice's, or per clipped face (pattern 0 = a whole lattice cell)
    half_pat, pat = _half_width_patterns(X, widths)
    r = half_pat[0]
    n_cells, n_u = int(np.prod(X.shape)), U.n_cells
    cap = None
    if kind == "corrected":
        cap = 0.0 if row_sum_cap is None else float(row_sum_cap)
    q = n if cap == 0.0 else n * n + n
    if n_samples is None:
        N = pair_sample_size(zeta, beta / (n_cells * n_u), n, kind, cap)
        beta_total = float(beta)
    else:
        N = int(n_samples)
        beta_total = min(1.0, n_cells * n_u * pair_failure_bound(N, zeta, n, kind, cap))
    gammas = [
        scenario_margin(lipschitz.L, zeta, h, w_bar, kind, 0.0 if cap is None else cap)
        for h in half_pat
    ]
    gamma = gammas[0]  # of a whole lattice cell; a clipped face cell uses its own

    theta = np.zeros((n_cells, n_u, n, n))
    offset = np.zeros((n_cells, n_u, n))
    reach = np.zeros((n_cells, n_u, n))
    succ = np.zeros((n_cells, n_u, n))
    enabled = np.zeros((n_cells, n_u), bool)
    first = np.zeros((n_cells, n_u, n), np.intp)
    last = np.zeros((n_cells, n_u, n), np.intp)
    lo_all = np.array([e[0] for e in X.edges])
    hi_all = np.array([e[-1] for e in X.edges])
    d_lo, d_hi = lo_all, hi_all
    if domain is not None:  # a reach box must also lie in the grid, else its cells are unknown
        d_lo = np.maximum(np.asarray(domain[0], float), lo_all)
        d_hi = np.minimum(np.asarray(domain[1], float), hi_all)
    from ..core.bound.updates import fingerprint_rows
    from .growth_bound import _transition_rows, _union_fp

    zero = np.zeros((1, n))
    kept, fps = [], []
    for c in range(n_cells):
        cl, ch = X.cell_boxes([c])
        lo, hi = cl[0], ch[0]
        center = (lo + hi) / 2.0
        r_c, g_c = (r, gamma) if pat is None else (half_pat[pat[c]], gammas[pat[c]])
        for p in range(n_u):
            u = U.points[p]
            xs, ws = sample_cell(lo, hi, w_bar, N, rng)
            Xp = np.asarray(simulate(xs, u, ws), float)
            nom = np.asarray(simulate(center[None], u, zero), float)[0]
            if record_data:
                fps.append(np.unique(fingerprint_rows(_transition_rows(xs, u, Xp))))
            if keep_draws:
                kept.append((xs, u, Xp))
            th, of = fit_scenario_growth(xs, Xp, center, nom, g_c, cap, theta_max)
            lam = th @ r_c + of + (g_c if kind == "paper" else 0.0)
            theta[c, p], offset[c, p], reach[c, p], succ[c, p] = th, of, lam, nom
            blo, bhi = nom - lam, nom + lam
            if np.all(blo >= d_lo) and np.all(bhi <= d_hi):
                enabled[c, p] = True
                tol = 1e-9 * widths  # rounding can only add cells
                first[c, p] = X.locate(np.clip(blo - tol, lo_all, hi_all)[None])[0]
                last[c, p] = X.locate(np.clip(bhi + tol, lo_all, hi_all)[None])[0]
    out = ScenarioGrowthAbstraction(
        X=X,
        U=U,
        tau=float(tau),
        w_bar=w_bar,
        lipschitz=lipschitz,
        kind=kind,
        zeta=float(zeta),
        beta=beta_total,
        gamma=gamma,
        q=q,
        n_samples=N,
        row_sum_cap=cap,
        theta=theta,
        offset=offset,
        reach=reach,
        nominal_succ=succ,
        enabled=enabled,
        first=first,
        last=last,
    )
    out.domain = _box(d_lo, d_hi)
    out.sampling = scenario_sampling(X, N, w_bar, float(tau))
    out._data_fp = _union_fp(fps) if record_data else None
    if keep_draws:
        from .growth_bound import _draws_data

        out.draws = _draws_data(kept, out.sampling)
    return _with_record(out, system, None)


def scenario_sampling(X, n_samples: int, w_bar, period=None):
    """The :class:`ddma.core.Sampling` record of the draw of paper Alg. 1: for each pair of
    a cell of ``X`` and an input point, ``n_samples`` i.i.d. points uniform on the cell
    (scheme ``"per_cell"``), each with its own w i.i.d. uniform on
    :math:`W = [-\\bar w, \\bar w]` (an input of the experiment)."""
    from ..core import Box, PerCellLaw, Sampling, SetLaw, Uncertainty

    wb = np.broadcast_to(np.asarray(w_bar, float), (X.ndim,))
    W = Box(-wb, wb)
    return Sampling(
        "per_cell",
        laws={"x_per_cell": PerCellLaw(X, "uniform", int(n_samples), per_input=True)},
        disturbance=Uncertainty(support=W, distribution=SetLaw(W)),
        period=period,
        source="ddma.methods.scenario_growth.build_scenario_abstraction",
        note="the nominal successor of each cell centre with w = 0 is observed too, per pair",
    )
