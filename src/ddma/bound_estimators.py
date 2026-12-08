"""Other ways to estimate derivative, Lipschitz and disturbance bounds from data.

:func:`ddma.estimate_derivative_bounds` implements the estimate of the TAC paper (Sec. IV):
a linear program fixes Jacobian bounds, then the disturbance bound w is the largest
residual over pairs of data points. This module gathers the other estimators that
data-driven abstraction papers use or cite, so that they can be compared on the same data
(survey: ``docs/methods/bound-estimators.md``):

==============================  =========================================================
function                        idea and source
==============================  =========================================================
:func:`estimate_jacobian_box`   smallest Jacobian box consistent with every pair, for a
                                *known* noise bound (set membership: Milanese and Novara
                                2004, Thm. 1; Jin, Khajenejad and Yong 2022, Eq. (17));
                                objective of the TAC paper, Eq. (32)
:func:`max_slope_lipschitz`     largest observed slope minus the noise margin (Strongin
                                1973 as discussed by Wood and Zhang 1996; Alanwar et al.
                                2023, Rem. 9; Jin, Khajenejad and Yong 2020, Eq. (12);
                                Calliess et al. 2020, Eq. (1))
:func:`evt_lipschitz`           extreme value theory: reverse Weibull fit of batch maxima
                                of slopes of nearby pairs (Wood and Zhang 1996; as used by
                                Kazemi et al. 2024, Alg. 2, on a simulator)
:func:`local_disturbance`       w from nearby pairs only, for a model that only uses data
                                near each cell (**new, unproven**)
==============================  =========================================================

Each returns a :class:`BoundEstimate`: Jacobian bounds ``J_lo``, ``J_hi`` (m, n), a
disturbance bound ``w`` (m,), and what can be said about its confidence. One statement is
proven here, for a *fresh pair* of independent samples, as in TAC Prop. 9, and never for
all points (which no finite data set can give): a bound fixed as the largest value of a
scalar over N independent pairs (a disjoint matching of i.i.d. points, nothing else fitted
on them) is exceeded by a fresh pair with probability at most eps, except on data of
probability at most (1 - eps)^N (scenario approach with one decision variable; Campi and
Garatti 2008, Thm. 2.4 with d = 1). :func:`max_slope_lipschitz` without ``center`` has it.

No statement for the others: the Jacobian box (its cost weights come from the same pairs,
while Campi and Garatti need a fixed objective, a unique solution or a tie-break rule, and
a feasible set with nonempty interior); the largest slope about a least-squares fit (the
fit uses the matched points); the extreme-value estimate (asymptotic; Wood and Zhang give
no finite-sample statement); the local disturbance bound (its pairs are chosen by distance,
so they are not independent scenarios). :func:`scenario_violation` gives the binomial tail
for d decision variables, for when such a statement is proven.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb, log
from typing import Optional

import numpy as np

__all__ = [
    "BoundEstimate",
    "estimate_jacobian_box",
    "evt_lipschitz",
    "lipschitz_jacobian_box",
    "local_disturbance",
    "matching_pairs",
    "max_slope_lipschitz",
    "near_pairs",
    "scenario_violation",
]


@dataclass(frozen=True)
class BoundEstimate:
    """Jacobian bounds and a disturbance bound estimated from data, with their confidence.

    ``J_lo``, ``J_hi`` (m, n): bounds on df_i/dz_j; ``w`` (m,): the disturbance interval is
    [-w, w]. ``method``: the estimator's name. ``n_scenarios``: number N of independent
    pairs behind a scenario statement (None: no statement). ``n_decision``: decision
    variables d of that statement per output. ``guarantee``: "scenario" (a fresh pair
    satisfies the bounds with probability >= 1 - eps except on data of probability at most
    beta, :func:`scenario_violation`), "asymptotic" or "none". ``info``: details (pairs,
    Lipschitz constants, fit parameters). ``source``: citation text.
    """

    J_lo: np.ndarray
    J_hi: np.ndarray
    w: np.ndarray
    method: str
    guarantee: str = "none"
    n_scenarios: Optional[int] = None
    n_decision: Optional[int] = None
    source: str = ""
    info: dict = field(default_factory=dict)

    def violation(self, beta: float) -> Optional[float]:
        """Violation level eps of one output at confidence 1 - beta (None if no statement).

        With m outputs, the union bound gives m * eps at confidence 1 - m * beta."""
        if self.guarantee != "scenario" or not self.n_scenarios:
            return None
        return scenario_violation(self.n_scenarios, self.n_decision or 1, beta)


_CHUNK = 1_000_000  # pairs evaluated at once


# ----------------------------------------------------------------------------- helpers
def _data(Z, R):
    Z = np.atleast_2d(np.asarray(Z, float))
    R = np.asarray(R, float)
    R = R[:, None] if R.ndim == 1 else R
    if R.shape[0] != Z.shape[0]:
        raise ValueError(f"Z has {Z.shape[0]} rows but R has {R.shape[0]}")
    if Z.shape[0] < 2:
        raise ValueError("need at least 2 data points")
    return Z, R


def _noise(noise, m):
    w0 = np.broadcast_to(np.asarray(0.0 if noise is None else noise, float), (m,)).copy()
    if np.any(w0 < 0):
        raise ValueError("noise bounds must be nonnegative")
    return w0


def matching_pairs(K: int, rng: Optional[np.random.Generator] = None):
    """A random disjoint matching of K points: index arrays (a, b) of floor(K/2) pairs.

    For i.i.d. points the pairs are i.i.d. scenarios (each point is used once)."""
    rng = np.random.default_rng() if rng is None else rng
    perm = rng.permutation(int(K))
    N = int(K) // 2
    return perm[0 : 2 * N : 2], perm[1 : 2 * N : 2]


def near_pairs(Z, radius, max_pairs: Optional[int] = None, rng=None):
    """All pairs (a, b), a < b, with |z_a - z_b|_j <= radius_j on every coordinate j.

    ``radius``: scalar or (n,). Pairs are chosen by distance, so they share points and are
    not independent scenarios. ``max_pairs``: keep a random subset of at most this many."""
    from scipy.spatial import cKDTree

    Z = np.atleast_2d(np.asarray(Z, float))
    r = np.broadcast_to(np.asarray(radius, float), (Z.shape[1],))
    if np.any(r <= 0):
        raise ValueError("radius must be positive")
    pairs = cKDTree(Z / r).query_pairs(1.0, p=np.inf, output_type="ndarray")
    if max_pairs is not None and len(pairs) > max_pairs:
        rng = np.random.default_rng() if rng is None else rng
        pairs = pairs[rng.choice(len(pairs), int(max_pairs), replace=False)]
    return pairs[:, 0], pairs[:, 1]


def scenario_violation(n_scenarios: int, n_decision: int, beta: float) -> float:
    """Smallest eps with sum_{i<d} C(N, i) eps^i (1 - eps)^(N - i) <= beta.

    Campi and Garatti 2008, Thm. 2.4: for a convex scenario program with d decision
    variables, N i.i.d. scenarios and a unique solution, the probability over the data that
    the solution's violation exceeds eps is at most that sum. For d = 1 the sum is
    (1 - eps)^N and eps = 1 - beta^(1/N) (TAC Prop. 9). Found by bisection."""
    N, d, beta = int(n_scenarios), int(n_decision), float(beta)
    if N < 1 or d < 1:
        raise ValueError("n_scenarios and n_decision must be at least 1")
    if not 0 < beta < 1:
        raise ValueError("beta must lie in (0, 1)")
    if d > N:
        return 1.0
    if d == 1:
        return 1.0 - beta ** (1.0 / N)

    def tail(eps):
        # in logs, so that large N does not underflow
        if eps <= 0:
            return 1.0
        if eps >= 1:
            return 0.0
        s = 0.0
        for i in range(d):
            s += np.exp(
                log(comb(N, i)) + i * log(eps) + (N - i) * _log1m(eps)
            )  # fmt: skip
        return s

    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if tail(mid) > beta:
            lo = mid
        else:
            hi = mid
    return hi


def _log1m(x):
    """log(1 - x), accurate for small x."""
    return float(np.log1p(-x))


# ----------------------------------------------------------------------------- estimators
def estimate_jacobian_box(
    Z,
    R,
    noise,
    pairs: str | tuple = "matching",
    rng: Optional[np.random.Generator] = None,
) -> BoundEstimate:
    """A Jacobian box of least summed width consistent with matched pairs, known noise bound.

    Data r_k in f(z_k) + [-noise, noise]. For every pair (a, b) of ``pairs``, any f whose
    Jacobian lies in [J_lo, J_hi] satisfies (mean value theorem, componentwise)

        r_a - r_b <= J_hi (z_a - z_b)^+ + J_lo (z_a - z_b)^- + 2 noise,

    and the same with a and b exchanged, where (.)^+ = max(., 0), (.)^- = min(., 0). These
    are the constraints of the TAC paper's program (32) with w fixed to the known noise
    bound instead of a decision variable, which is the set-membership idea of Milanese and
    Novara (2004, Sec. 3, Thm. 1 and Eq. (14): the smallest bound on the gradient norm for
    which the data are not falsified) applied to a Jacobian box, as Jin, Khajenejad and
    Yong (2022, Eq. (17)) do. Per output, a linear program minimises the summed width of
    the pair envelopes, sum over pairs of (J_hi - J_lo) |z_a - z_b|, the TAC objective (32) for both
    orientations.

    ``pairs``: "matching" (default; a random disjoint matching, floor(K/2) pairs) or an
    index pair (a, b). Only these pairs are checked, and "least" means least summed width,
    not least under inclusion. No scenario statement: the cost weights |z_a - z_b| come
    from the same pairs, and Campi and Garatti (2008) need a fixed objective and a unique
    solution (or a tie-break rule), which this linear program does not have (HiGHS returns
    a vertex). A statement would need weights fixed in advance or from separate data and a
    minimum-norm tie-break (not implemented). The program is infeasible only when two matched
    points with the same z have outputs more than twice the noise bound apart (wide enough
    bounds fit every other pair): ValueError, as data that falsify the noise bound.

    ``w`` of the result is the noise bound itself.
    """
    from scipy.optimize import linprog

    Z, R = _data(Z, R)
    K, n = Z.shape
    m = R.shape[1]
    w0 = _noise(noise, m)
    if isinstance(pairs, str):
        if pairs != "matching":
            raise ValueError("pairs must be 'matching' or an index pair (a, b)")
        a, b = matching_pairs(K, rng)
    else:
        a, b = (np.asarray(p, np.intp) for p in pairs)
    dz = Z[a] - Z[b]
    P, Nn = np.maximum(dz, 0), np.minimum(dz, 0)
    dY = R[a] - R[b]
    # variables [J_lo (n), J_hi (n)]
    A_ub = np.vstack(
        [
            -np.hstack([Nn, P]),  # dy <= J_hi P + J_lo N + 2 w
            np.hstack([P, Nn]),  # -dy <= -(J_lo P + J_hi N) + 2 w
            np.hstack([np.eye(n), -np.eye(n)]),  # J_lo <= J_hi
        ]
    )
    absdz = np.abs(dz).sum(0)
    c = np.concatenate([-absdz, absdz])
    J_lo = np.zeros((m, n))
    J_hi = np.zeros((m, n))
    for i in range(m):
        b_ub = np.concatenate([2 * w0[i] - dY[:, i], 2 * w0[i] + dY[:, i], np.zeros(n)])
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (2 * n), method="highs")
        if res.status == 2:
            raise ValueError(
                f"output {i}: no Jacobian box fits the data with noise bound {w0[i]} "
                "(the data falsify it)"
            )
        if res.status != 0:
            raise RuntimeError(f"LP for output {i} failed: {res.message}")
        J_hi[i] = res.x[n:]
        J_lo[i] = np.minimum(res.x[:n], J_hi[i])
    return BoundEstimate(
        J_lo, J_hi, w0, "jacobian_box", "none", None, None,
        "Milanese and Novara 2004, Sec. 3, Thm. 1 and Eq. (14); "
        "Jin, Khajenejad and Yong 2022, Eq. (17); objective: TAC 2024, Eq. (32)",
        {"pairs": (a, b)},
    )  # fmt: skip


def _slopes(Z, R, a, b, w0, center):
    dz = np.abs(Z[a] - Z[b]).max(axis=1)
    ok = dz > 0
    dY = R[a] - R[b]
    if center is not None:
        dY = dY - (Z[a] - Z[b]) @ center.T
    s = (np.abs(dY[ok]) - 2 * w0) / dz[ok, None]
    return s


def _least_squares(Z, R):
    A = np.hstack([Z, np.ones((len(Z), 1))])
    coef, *_ = np.linalg.lstsq(A, R, rcond=None)
    return coef[:-1].T  # (m, n)


def max_slope_lipschitz(
    Z,
    R,
    noise=0.0,
    pairs: str | tuple = "matching",
    center: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
) -> BoundEstimate:
    """Lipschitz constant per output as the largest observed slope, noise margin removed.

    L_i = max(0, max over pairs of (|r_a,i - r_b,i| - 2 noise_i) / |z_a - z_b|_inf), the
    estimate of Jin, Khajenejad and Yong (2020, Eq. (12), noise on the outputs only), of
    Calliess et al. (2020, Eq. (1), lambda = 2 noise) and, without noise, of Alanwar et
    al. (2023, Rem. 9) and of Strongin's rule before its safety factor r > 1 (as discussed
    by Wood and Zhang 1996). On noise-free data it is a lower bound on the true constant.

    ``center="least_squares"`` first removes a least-squares linear fit M (an affine fit
    of r on z, as the model of Alanwar et al. 2023, Alg. 6) and bounds the slope of the
    rest, g = f - M z.

    The Jacobian box returned is M +- L_i in every entry of row i (M = 0 without
    ``center``): if |g_i(z) - g_i(z')| <= L_i |z - z'|_inf for all z, z', the gradient of
    g_i has 1-norm at most L_i, so each of its entries lies in [-L_i, L_i] [elementary].
    ``w`` is the noise bound.

    ``pairs="matching"`` (default): a random disjoint matching, so L_i is the largest of
    N i.i.d. scalars (N = matched pairs with z_a != z_b) and carries the scenario statement
    with d = 1 for the slope inequality of a fresh pair (Campi and Garatti 2008, Thm. 2.4;
    the bound then holds for the fresh pair's slope, not for the box). Not with
    ``center``: the fit uses the matched points, so the slopes are not independent.
    Norms: ddma uses the infinity norm; the sources use the 2-norm (Alanwar), a p-norm
    with an input-noise margin (Jin) or a metric to a power (Calliess). ``"all"``: every
    pair (no statement; O(K^2) memory, only for small K) or an index pair (a, b).
    """
    Z, R = _data(Z, R)
    K, n = Z.shape
    m = R.shape[1]
    w0 = _noise(noise, m)
    if isinstance(pairs, str):
        if pairs == "matching":
            a, b = matching_pairs(K, rng)
            guarantee, N = "scenario", len(a)
        elif pairs == "all":
            a, b = np.triu_indices(K, 1)
            guarantee, N = "none", None
        else:
            raise ValueError("pairs must be 'matching', 'all' or an index pair (a, b)")
    else:
        a, b = (np.asarray(p, np.intp) for p in pairs)
        guarantee, N = "none", None
    if center not in (None, "least_squares"):
        raise ValueError("center must be None or 'least_squares'")
    M = _least_squares(Z, R) if center else np.zeros((m, n))
    s = _slopes(Z, R, a, b, w0, M if center else None)
    L = np.maximum(s.max(axis=0), 0.0) if len(s) else np.zeros(m)
    J_lo, J_hi = lipschitz_jacobian_box(L, M)
    if center or not len(s):
        guarantee, N = "none", None
    elif N is not None:
        N = len(s)  # pairs with z_a == z_b carry no slope
    return BoundEstimate(
        J_lo, J_hi, w0, "max_slope", guarantee, N, 1 if N else None,
        "Jin, Khajenejad and Yong 2020, Eq. (12); Calliess et al. 2020, Eq. (1); "
        "Alanwar et al. 2023, Rem. 9",
        {"L": L, "M": M, "center": center, "pairs": (a, b)},
    )  # fmt: skip


def lipschitz_jacobian_box(L, M=None, n: Optional[int] = None):
    """Jacobian box M +- L_i (every entry of row i) from inf-norm Lipschitz constants L of
    f - M z [elementary: the gradient's 1-norm is at most L_i]. Without ``M``, give the
    number ``n`` of columns (default 1). Returns (J_lo, J_hi), each (m, n)."""
    L = np.asarray(L, float).ravel()
    M = np.zeros((L.size, 1 if n is None else int(n))) if M is None else np.asarray(M, float)
    return M - L[:, None], M + L[:, None]


def evt_lipschitz(
    Z,
    R,
    radius,
    noise=0.0,
    n_batch: int = 100,
    m_batches: int = 50,
    center: Optional[str] = None,
    max_spread: float = 10.0,
    max_pairs: Optional[int] = 1_000_000,
    rng: Optional[np.random.Generator] = None,
) -> BoundEstimate:
    """Lipschitz constant per output by extreme value theory (Wood and Zhang 1996).

    Draws ``m_batches`` batches of ``n_batch`` pairs among the data pairs at distance at
    most ``radius`` (per coordinate; :func:`near_pairs`), takes the largest slope of each
    batch (noise margin removed as in :func:`max_slope_lipschitz`), fits a reverse Weibull
    law to the batch maxima and returns its location (the upper end of its support), never
    below the largest observed slope. Wood and Zhang sample pairs in small balls of a
    function they can evaluate; Kazemi et al. (2024, Alg. 2) do the same on a simulator
    (:func:`ddma.scenario_growth.estimate_flow_lipschitz`). Here the pairs come from a
    fixed data set, so batches may share pairs when there are few near pairs.

    The maximum-likelihood fit of the three-parameter reverse Weibull law is irregular
    (the likelihood is unbounded at the largest maximum when the shape is below 1, and the
    plain fit often runs off to a huge location). The fit starts above the largest
    maximum; a location further than ``max_spread`` times the spread of the maxima above
    the largest one counts as a failed fit (``info["fit_ok"]``) and the largest observed
    slope is used instead. ``max_pairs`` caps the near pairs kept (a random subset), so that
    memory stays bounded; only ``m_batches * n_batch`` slopes are drawn from them.

    No finite-sample statement: the fit is asymptotic (guarantee "asymptotic"). The
    Jacobian box is as in :func:`max_slope_lipschitz`.
    """
    from scipy.stats import weibull_max

    Z, R = _data(Z, R)
    K, n = Z.shape
    m = R.shape[1]
    w0 = _noise(noise, m)
    rng = np.random.default_rng() if rng is None else rng
    a, b = near_pairs(Z, radius, max_pairs, rng)
    if center not in (None, "least_squares"):
        raise ValueError("center must be None or 'least_squares'")
    M = _least_squares(Z, R) if center else np.zeros((m, n))
    s = _slopes(Z, R, a, b, w0, M if center else None)
    if len(s) == 0:
        raise ValueError("no pair of distinct data points within the radius; increase it")
    L = np.zeros(m)
    locs, fit_ok = [], []
    for i in range(m):
        maxima = np.array(
            [s[rng.integers(0, len(s), n_batch), i].max() for _ in range(int(m_batches))]
        )
        top, spread = maxima.max(), np.ptp(maxima)
        if spread == 0:
            loc, ok = top, True
        else:
            # start at a location above the largest maximum; the plain maximum-likelihood
            # fit often runs off to a huge location (a Gumbel-like limit)
            try:
                _, loc, _ = weibull_max.fit(maxima, 1.0, loc=top + spread, scale=2 * spread)
            except Exception:  # the fit's optimiser can fail on degenerate maxima
                loc = np.inf
            ok = bool(np.isfinite(loc) and loc <= top + max_spread * spread)
        locs.append(float(loc))
        fit_ok.append(ok)
        L[i] = max(loc if ok else top, top, 0.0)
    J_lo, J_hi = lipschitz_jacobian_box(L, M)
    return BoundEstimate(
        J_lo, J_hi, w0, "evt", "asymptotic", None, None,
        "Wood and Zhang 1996; Kazemi et al. 2024, Alg. 2",
        {"L": L, "M": M, "center": center, "n_near_pairs": len(a), "weibull_loc": locs,
         "fit_ok": fit_ok},
    )  # fmt: skip


def local_disturbance(
    Z,
    R,
    J_lo,
    J_hi,
    radius,
    max_pairs: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> BoundEstimate:
    """Disturbance bound from nearby pairs only (**new, unproven**).

    As step 2 of the TAC paper (Eq. (33)), w_i is half the largest residual
    r_a,i - r_b,i - J_hi_i (z_a - z_b)^+ - J_lo_i (z_a - z_b)^-, but only over pairs at
    distance at most ``radius`` per coordinate (:func:`near_pairs`). Pairs far apart put
    the nonlinearity the Jacobian bounds miss into w; near pairs do not. The result is
    meant for a model that compares a point only with data near it (within ``radius``),
    such as the cell-local bounded-derivative bounds of the comparison harness; a model
    that propagates bounds across the whole domain needs the bounds to hold for far pairs
    too. No statement: the pairs are chosen by distance and share points. Every near pair
    is used unless ``max_pairs`` asks for a random subset (which can only lower w;
    ``info["subsampled"]`` says so).
    """
    Z, R = _data(Z, R)
    J_lo, J_hi = np.atleast_2d(J_lo).astype(float), np.atleast_2d(J_hi).astype(float)
    a, b = near_pairs(Z, radius, max_pairs, rng)
    if len(a) == 0:
        raise ValueError("no pair of data points within the radius; increase it")
    w = np.zeros(R.shape[1])
    for k0 in range(0, len(a), _CHUNK):
        ca, cb = a[k0 : k0 + _CHUNK], b[k0 : k0 + _CHUNK]
        for s0, s1 in ((ca, cb), (cb, ca)):
            dz = Z[s0] - Z[s1]
            slack = R[s0] - R[s1] - np.maximum(dz, 0) @ J_hi.T - np.minimum(dz, 0) @ J_lo.T
            w = np.maximum(w, 0.5 * slack.max(axis=0))
    return BoundEstimate(
        J_lo, J_hi, w, "local_w", "none", None, None,
        "new, unproven (step 2 of TAC 2024, Eq. (33), on near pairs)",
        {"n_pairs": len(a), "subsampled": max_pairs is not None and len(a) >= max_pairs,
         "radius": np.broadcast_to(radius, (Z.shape[1],)).copy()},
    )  # fmt: skip
