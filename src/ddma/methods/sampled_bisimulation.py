"""Symbolic models with an alternating bisimulation function found from sampled data
(Lavaei and Frazzoli 2023).

Catalogue #40 of ddma's abstraction plan (wave 7, roadmap M2.19). The step map
:math:`f` of a deterministic system is unknown; it can be run from chosen states. The symbolic
model steps each cell centre once per input and rounds the successor to its cell's centre. A
function :math:`V(x, \\hat x)` that stays small along both systems, an *alternating
bisimulation function* (ABF), is fitted on samples by a linear program, and a Lipschitz
constant carries its inequality from the samples to every state.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`c_q` [:math:`\\hat x`]: the centre of cell :math:`q`; :math:`u_p` [:math:`\\nu`];
  :math:`d = x - c_q`; :math:`\\delta(q, p)`: the cell of :math:`f(c_q, u_p)`
  [:math:`\\hat f = Q \\circ f`, (2.3)].
- :math:`V(d)`: the ABF, here a function of :math:`d` (every example of the source is).
- :math:`\\gamma` [:math:`\\tilde\\gamma`], :math:`\\tilde\\rho`: the constants of
  :math:`V(f(x, u_p) - c_{\\delta(q, p)}) \\le \\gamma V(x - c_q) + \\tilde\\rho` ((4.2),
  :math:`\\varphi_2 \\le 0`); :math:`\\sigma`: :math:`\\sigma \\|d\\|^2 \\le V(d)` ((3.1)).
- :math:`\\mu` [:math:`\\mu_N^*`]: optimal value of the sampled program (4.3);
  :math:`\\varepsilon_k` [:math:`\\epsilon_k`]: the source's threshold;
  :math:`L_\\varphi` [:math:`\\mathcal I_{\\varphi_k}`]: Lipschitz constant of the
  constraints in :math:`x`; :math:`\\beta`: 1 - confidence; :math:`N`: number of samples;
  :math:`\\zeta`: violation level.

What the source gives (:func:`source_sample_size`, :func:`source_lipschitz_linear`,
:func:`source_lipschitz_nonlinear`, :func:`source_program`)
-----------------------------------------------------------------------------------------

Thm. 5.1: solve (4.3), minimise :math:`\\mu` subject to :math:`\\varphi_1, \\varphi_2 \\le \\mu`
at N i.i.d. uniform samples; if :math:`\\mu + \\max_k \\varepsilon_k \\le 0`, V is an ABF with
confidence :math:`1 - \\beta`, and :math:`R = \\{V \\le \\rho\\}` is an approximate alternating
bisimulation relation (Thm. 3.3). These functions are for the reproduction. The certificates
printed in the source's case studies do not satisfy the source's own conditions, and their
relation :math:`\\{V \\le \\rho\\}` is empty (see the method page).

What ddma builds (:func:`build_sampled_model`, theory register R-0091)
----------------------------------------------------------------------

:math:`V(d) = d^\\top P d` with :math:`I \\preceq P \\preceq \\bar p I`, enforced by diagonal
dominance (the source's Remark 5.5). Then :math:`\\varphi_1` holds by construction and needs no
samples, no constant term is needed, and :math:`(q, q)` is always related, so the relation is
never empty. For each :math:`(\\gamma, \\bar p)` of a finite list, a linear program minimises
:math:`\\tilde\\rho` subject to :math:`\\varphi_2 \\le -m` at the samples and to
:math:`V \\le \\rho = \\tilde\\rho / (1 - \\gamma)` on each cell around its centre (every state is
related to its own cell). The margin :math:`m` is

- ``sampling="grid"``: :math:`m = L_\\varphi\\, \\varrho`, :math:`\\varrho` the covering radius of a
  grid of samples: holds for certain, no confidence (`samari2026datadriven` Thm. 2, (8));
- ``sampling="iid"``: :math:`m = L_\\varphi\\, \\kappa^{-1}(\\zeta)` with :math:`\\kappa(r)` the
  smallest probability of a ball of radius r in X (`lavaei2023symbolic` Lemma 5.2) and
  :math:`\\zeta` the violation level that N samples give at confidence :math:`1 - \\beta`
  (`mohajerinesfahani2015performance` Thm. 4.1, Prop. 3.8; `samari2026datadriven` Thm. 2, (6)).

:math:`R = \\{(x, q) : V(x - c_q) \\le \\rho\\}` then satisfies: from a related pair, the same input
leads to a related pair. Precision :math:`\\sqrt{\\rho / \\lambda_{\\min}(P)}` (Euclidean).

Limits: no disturbance; the Lipschitz constant of :math:`f` is given, not estimated; a small
precision needs a system whose trajectories approach each other (incremental stability), since
the inequality is asked for all pairs :math:`(x, q)`.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation
from .scenario_growth import binomial_tail

__all__ = [
    "source_sample_size",
    "source_lipschitz_linear",
    "source_lipschitz_nonlinear",
    "SourceProgram",
    "source_program",
    "check_source_certificate",
    "corner_ball_probability",
    "covering_radius",
    "violation_level",
    "iid_radius",
    "SampledSymbolicModel",
    "build_sampled_model",
    "SampledSafetyController",
    "safety_controller",
]

LF = "lavaei2023datadriven"
LAV = "lavaei2023symbolic"
MESL = "mohajerinesfahani2015performance"
SURVEY = "samari2026datadriven"
TABUADA = "tabuada2009verification"
LP_TOL = 1e-7  # tolerance of the linear programs (HiGHS default)
BLOCK = 64  # samples per block of the separation oracle
MAX_BLOCK_CELLS = 2e7  # (blocks of samples) x cells held at once, about 2 GB
GAMMAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
P_MAX = (1.0, 2.0, 4.0)


# ---------------------------------------------------------------- the source's formulas
def source_sample_size(eps, lipschitz, beta: float, n: int, n_decisions: int) -> int:
    """The number of samples :math:`\\bar N(\\bar\\varepsilon, \\beta)` of the source's (5.1), as
    printed: the least N with :math:`\\sum_k \\sum_{i<r} \\binom N i \\bar\\varepsilon_k^i (1 -
    \\bar\\varepsilon_k)^{N-i} \\le \\beta`, :math:`\\bar\\varepsilon_k = (\\varepsilon_k / L_k)^n`.

    ``eps``, ``lipschitz``: one number or one per value of :math:`\\tilde\\gamma`; ``n``: state
    dimension; ``n_decisions``: r. As printed it does not divide by the volume of X, and a
    Euclidean ball at a corner of a unit square has probability :math:`\\pi r^2 / 4`, not
    :math:`r^2` (:func:`corner_ball_probability`, `lavaei2023symbolic` Lemma 5.2)."""
    e, L = np.broadcast_arrays(np.atleast_1d(eps).astype(float), np.atleast_1d(lipschitz))
    if np.any(e <= 0) or np.any(e >= L):
        raise ValueError("need 0 < eps < lipschitz")
    return _least_samples((e / L) ** n, beta, n_decisions)


def _least_samples(zetas, beta: float, r: int) -> int:
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")

    def fail(N):
        return sum(binomial_tail(N, float(z), r) for z in zetas)

    hi = max(int(r), 1)
    while fail(hi) > beta:
        hi *= 2
    lo = int(r)
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if fail(mid) <= beta else (mid + 1, hi)
    return lo


def source_lipschitz_linear(A_norm, B_norm, x_max, u_max, delta, gamma, p_min, p_max) -> float:
    """:math:`\\max\\{I_1, I_{2k}\\}` of the source's Lemma 5.4 (linear system, quadratic ABF):
    norms of A and B, :math:`\\|x\\| \\le` ``x_max``, :math:`\\|u\\| \\le` ``u_max``, ``delta`` the
    state discretisation parameter (2.4), eigenvalue bounds of P."""
    i1 = 4 * x_max * (p_min + p_max)
    i2 = 2 * p_max * (
        2 * A_norm**2 * x_max + 2 * A_norm * B_norm * u_max + A_norm * delta + 2 * x_max * gamma
    )  # fmt: skip
    return float(max(i1, i2))


def source_lipschitz_nonlinear(f_max, J_norm, x_max, delta, gamma, p_min, p_max) -> float:
    """:math:`\\max\\{I_1, I_{2k}\\}` of the source's Lemma 5.6 (nonlinear system, quadratic ABF):
    :math:`\\|f\\| \\le` ``f_max``, :math:`\\|\\partial_x f\\| \\le` ``J_norm``."""
    i1 = 4 * x_max * (p_min + p_max)
    i2 = 2 * p_max * (2 * f_max * J_norm + f_max * delta + 2 * x_max * gamma)
    return float(max(i1, i2))


# ---------------------------------------------------------------- functions of d = x - c_q
class _Separable:
    """:math:`\\sum_j a_j d_{i_j}^{p_j} + a_0`, even powers; ``terms`` a list of (i, p)."""

    def __init__(self, terms, coef, const=0.0):
        self.terms = [(int(i), int(p)) for i, p in terms]
        if any(p < 2 or p % 2 for _, p in self.terms):
            raise ValueError("powers must be even and at least 2")
        self.coef = np.asarray(coef, float)
        self.const = float(const)

    def value(self, d):
        return self.const + sum(a * d[..., i] ** p for a, (i, p) in zip(self.coef, self.terms))

    def features(self, d):
        return np.stack([d[..., i] ** p for i, p in self.terms] + [np.ones(d.shape[:-1])], -1)

    def bounds(self, d, h):
        """Lower and upper bound of the function on the box d + [-h, h]."""
        lo = hi = self.const
        for a, (i, p) in zip(self.coef, self.terms):
            m = np.abs(d[..., i])
            t_lo, t_hi = np.maximum(m - h[..., i], 0.0) ** p, (m + h[..., i]) ** p
            lo = lo + (a * t_lo if a >= 0 else a * t_hi)
            hi = hi + (a * t_hi if a >= 0 else a * t_lo)
        return lo, hi


class _Quadratic:
    """:math:`d^\\top P d`, P positive semidefinite."""

    def __init__(self, P):
        self.P = np.asarray(P, float)

    def value(self, d):
        return np.sum((d @ self.P) * d, axis=-1)

    def features(self, d):
        n = d.shape[-1]
        return np.stack(
            [d[..., i] * d[..., j] * (1 if i == j else 2) for i, j in _pairs(n)], axis=-1
        )

    def bounds(self, d, h):
        g = d @ self.P
        v = np.sum(g * d, axis=-1)
        s = 2 * np.sum(np.abs(g) * h, axis=-1)
        q = np.sum((h @ np.abs(self.P)) * h, axis=-1)
        return np.maximum(v - s, 0.0), v + s + q


def _pairs(n):
    return [(i, j) for i in range(n) for j in range(i, n)]


# ---------------------------------------------------------------- separation oracle
def _blocks(x, size):
    """Row indices (B, size) of blocks of nearby samples (median splits of the widest side;
    a short block repeats its last row)."""
    out, stack = [], [np.arange(len(x))]
    while stack:
        idx = stack.pop()
        if len(idx) <= size:
            out.append(np.concatenate([idx, np.full(size - len(idx), idx[-1])]))
            continue
        j = int(np.argmax(np.ptp(x[idx], axis=0)))
        half = max(size, (len(idx) // 2 // size) * size)
        part = idx[np.argpartition(x[idx, j], half - 1)]
        stack += [part[:half], part[half:]]
    return np.array(out, np.int64)


class _Samples:
    """The samples in blocks, with the bounding box of each block and of its successors."""

    def __init__(self, x, xp, centers, successor):
        x, xp = np.asarray(x, float), np.asarray(xp, float)
        self.x, self.xp, self.c, self.succ = x, xp, centers, successor
        self.idx = _blocks(x, BLOCK)
        self.mx, self.hx = self._box(x)
        self.boxes = [self._box(xp[:, p]) for p in range(xp.shape[1])]

    def _box(self, v):
        w = v[self.idx]
        lo, hi = w.min(1), w.max(1)
        return (lo + hi) / 2, (hi - lo) / 2

    def _scan(self, bound, value, thr, cap, top):
        """Among (block, column) pairs with ``bound`` > thr, the samples whose ``value`` is
        > thr: up to ``top`` rows (value, sample, column) and whether pairs were left out."""
        b, q = np.nonzero(bound > thr)
        left = len(b) > cap
        if left:
            keep = np.argpartition(-bound[b, q], cap)[:cap]
            b, q = b[keep], q[keep]
        found = []
        for a in range(0, len(b), 20_000):
            bb, qq = b[a : a + 20_000], q[a : a + 20_000]
            i = self.idx[bb]
            v = value(i, qq)
            k = np.argmax(v, axis=1)
            v = v[np.arange(len(v)), k]
            ok = np.flatnonzero(v > thr)
            ok = ok[np.argsort(-v[ok])[:top]]
            found += [(float(v[r]), int(i[r, k[r]]), int(qq[r])) for r in ok]
        return sorted(found, reverse=True)[:top], left

    def _all(self, one, n_col, top):
        cap = 4_000
        while True:
            rows, left = [], False
            for p in range(n_col):
                r, rest = one(p, cap)
                rows += [(*t, p) for t in r]
                left |= rest
            if rows or not left:
                return sorted(rows, reverse=True)[:top]
            cap *= 16

    def violations(self, V, gamma, thr, top=40):
        """Rows (value, i, q, p) with :math:`V(x_i^+ - c_{\\delta(q,p)}) - \\gamma V(x_i - c_q)
        > thr` (the largest found; empty only when no sample violates)."""
        lo = V.bounds(self.mx[:, None] - self.c[None], self.hx[:, None])[0]

        def one(p, cap):
            q_on = np.flatnonzero(self.succ[:, p] >= 0)
            if not len(q_on):
                return [], False
            cells, inv = np.unique(self.succ[q_on, p], return_inverse=True)
            m, h = self.boxes[p]
            up = V.bounds(m[:, None] - self.c[cells][None], h[:, None])[1]
            bound = up[:, inv] - gamma * lo[:, q_on]

            def value(i, k):
                q = q_on[k]
                dp = self.xp[i, p] - self.c[self.succ[q, p]][:, None]
                return V.value(dp) - gamma * V.value(self.x[i] - self.c[q][:, None])

            r, rest = self._scan(bound, value, thr, cap, max(3, top // 8))
            return [(v, i, int(q_on[k])) for v, i, k in r], rest

        return self._all(one, self.succ.shape[1], top)

    def exceed(self, G, thr, top=40):
        """Rows (value, i, q, 0) with :math:`G(x_i - c_q) > thr`."""
        up = G.bounds(self.mx[:, None] - self.c[None], self.hx[:, None])[1]

        def one(_, cap):
            return self._scan(
                up, lambda i, q: G.value(self.x[i] - self.c[q][:, None]), thr, cap, top
            )

        return self._all(one, 1, top)

    def pair(self, rows):
        """Differences (d, d+) of the rows (value, i, q, p)."""
        i, q, p = (np.array([r[k] for r in rows], np.int64) for k in (1, 2, 3))
        return self.x[i] - self.c[q], self.xp[i, p] - self.c[self.succ[q, p]]


def _linprog(cost, A, b, bounds):
    from ..numerics._linprog import linprog_twice

    r = linprog_twice(cost, A_ub=A, b_ub=b, bounds=bounds)
    if r.status == 2:
        return None
    if r.status != 0:
        raise RuntimeError(f"linear program failed: {r.message}")
    return r.x


# ---------------------------------------------------------------- the source's program
@dataclass(frozen=True, eq=False)
class SourceProgram:
    """Solution of the sampled program (4.3) of the source for one :math:`\\tilde\\gamma`:
    optimal value ``mu``, ``sigma``, coefficients ``eta`` of the powers in ``terms`` (index,
    power) and the constant term ``const``."""

    gamma: float
    mu: float
    sigma: float
    eta: np.ndarray
    const: float
    terms: tuple
    rho_tilde: float


def source_program(
    x, successors, centers, successor, terms, gammas, rho_tilde: float, coef_bound: float,
    max_rounds: int = 200,
) -> list[SourceProgram]:  # fmt: skip
    """Solve the source's program (4.3) for each :math:`\\tilde\\gamma` of ``gammas`` with
    :math:`\\tilde\\rho` fixed, as in its case studies.

    ``x`` (N, n) samples, ``successors`` (N, k, n) their successors per input, ``centers``
    (M, n), ``successor`` (M, k) the symbolic transitions, ``terms`` the powers (i, p) of the
    ABF :math:`\\sum_j \\eta_j d_{i_j}^{p_j} + \\eta_0`, every coefficient in [-``coef_bound``,
    ``coef_bound``]. All N M k constraints are enforced (cutting planes with exact bounds on
    blocks of samples). :math:`\\sigma \\ge 0` is allowed to be 0, which the source excludes:
    ``mu`` is then a lower bound of the source's optimal value."""
    S = _Samples(x, successors, np.asarray(centers, float), np.asarray(successor))
    n, z = S.x.shape[1], len(terms)
    out = []
    # variables: eta_1..eta_z, eta_0, sigma, mu
    bounds = [(-coef_bound, coef_bound)] * (z + 1) + [(0, None), (None, None)]
    cost = np.zeros(z + 3)
    cost[-1] = 1.0
    proto = _Separable(terms, np.zeros(z))
    for g in gammas:
        d0 = S.x[:1] - S.c
        A, b = _source_rows(proto, d0, None, g, rho_tilde)
        A, b = [A], [b]
        k0 = np.argwhere(S.succ >= 0)[:: max(1, S.succ.size // 50)]
        d, dp = S.pair([(0, 0, q, p) for q, p in k0])
        r2 = _source_rows(proto, d, dp, g, rho_tilde)
        A.append(r2[0])
        b.append(r2[1])
        for _ in range(max_rounds):
            y = _linprog(cost, np.vstack(A), np.concatenate(b), bounds)
            V = _Separable(terms, y[:z], y[z])
            G = _Separable(
                list(terms) + [(i, 2) for i in range(n)],
                np.concatenate([-y[:z], np.full(n, y[z + 1])]), -y[z],
            )  # fmt: skip
            v1 = S.exceed(G, y[-1] + LP_TOL)
            v2 = S.violations(V, g, rho_tilde + y[-1] + LP_TOL)
            if not v1 and not v2:
                break
            if v1:
                i, q = (np.array([r[k] for r in v1]) for k in (1, 2))
                r1 = _source_rows(proto, S.x[i] - S.c[q], None, g, rho_tilde)
                A.append(r1[0])
                b.append(r1[1])
            if v2:
                r2 = _source_rows(proto, *S.pair(v2), g, rho_tilde)
                A.append(r2[0])
                b.append(r2[1])
        else:
            raise RuntimeError("the cutting planes did not converge")
        out.append(
            SourceProgram(float(g), float(y[-1]), float(y[z + 1]), y[:z], float(y[z]),
                          tuple(terms), float(rho_tilde))
        )  # fmt: skip
    return out


def _source_rows(proto, d, dp, gamma, rho_tilde):
    """Rows of (4.3) in (eta, eta_0, sigma, mu): phi_1 when ``dp`` is None, else phi_2."""
    F = proto.features(d)
    one = np.ones((len(d), 1))
    if dp is None:
        return np.hstack([-F, np.sum(d * d, -1, keepdims=True), -one]), np.zeros(len(d))
    return (
        np.hstack([proto.features(dp) - gamma * F, 0 * one, -one]),
        np.full(len(d), float(rho_tilde)),
    )


def check_source_certificate(
    x, successors, centers, successor, terms, eta, const, sigma, gamma, rho_tilde, rho
) -> dict:
    """The source's conditions for a given ABF at the samples ``x``: the largest
    :math:`\\varphi_1` and :math:`\\varphi_2` of (4.2) (an ABF needs both :math:`\\le 0`), the
    share of (sample, centre, input) triples with :math:`\\varphi_2 > 0`, the smallest V, and
    whether :math:`\\{V \\le \\rho\\}` (3.3) holds any (sample, centre) pair."""
    x, c = np.asarray(x, float), np.asarray(centers, float)
    V = _Separable(terms, eta, const)
    d = x[:, None] - c[None]
    v = V.value(d)
    worst, bad, total = -np.inf, 0, 0
    for p in range(successor.shape[1]):
        on = successor[:, p] >= 0
        dp = successors[:, p][:, None] - c[successor[on, p]][None]
        phi = V.value(dp) - gamma * v[:, on] - rho_tilde
        worst = max(worst, float(phi.max(initial=-np.inf)))
        bad += int((phi > 0).sum())
        total += phi.size
    return {
        "phi_1": float((sigma * np.sum(d * d, -1) - v).max()),
        "phi_2": worst,
        "violated": bad / max(total, 1),
        "min_V": float(v.min()),
        "relation_nonempty": bool(np.any(v <= rho)),
    }


# ---------------------------------------------------------------- margins
def corner_ball_probability(radius: float, widths) -> float:
    """:math:`\\kappa(r)`: a lower bound on the probability of a Euclidean ball of radius r
    centred in a box with side lengths ``widths``, for the uniform law; attained at a corner
    when r is at most the smallest side (`lavaei2023symbolic` Lemma 5.2, (5.6)). For a larger
    r the value at the smallest side is returned."""
    a = np.asarray(widths, float)
    n = a.size
    r = min(float(radius), float(a.min()))
    return float(math.pi ** (n / 2) * r**n / (2**n * math.gamma(n / 2 + 1) * np.prod(a)))


def iid_radius(zeta: float, widths) -> float:
    """:math:`\\kappa^{-1}(\\zeta)`, the inverse of :func:`corner_ball_probability`; refuses a
    ``zeta`` whose radius exceeds the smallest side (too few samples)."""
    a = np.asarray(widths, float)
    n = a.size
    r = float((zeta * np.prod(a) * 2**n * math.gamma(n / 2 + 1)) ** (1 / n) / math.sqrt(math.pi))
    if r > a.min():
        raise ValueError(
            f"violation level {zeta:.3g} needs a ball larger than the state set: take more samples"
        )
    return r


def violation_level(n_samples: int, beta: float, n_decisions: int, n_programs: int = 1) -> float:
    """The smallest :math:`\\zeta` (up to 1e-12 relative, from above) with ``n_programs`` times
    :func:`~ddma.methods.scenario_growth.binomial_tail` (N, :math:`\\zeta`, r) at most
    :math:`\\beta`: the violation level that N samples give for the best of ``n_programs`` convex
    programs with r variables (`mohajerinesfahani2015performance` Thm. 4.1)."""
    if not 0 < beta < 1:
        raise ValueError("beta must lie in (0, 1)")
    if n_samples <= n_decisions:
        raise ValueError("need more samples than decision variables")
    lo, hi = 0.0, 1.0 - 1e-15
    while hi - lo > 1e-12 * hi:
        mid = (lo + hi) / 2
        if n_programs * binomial_tail(n_samples, mid, n_decisions) <= beta:
            hi = mid
        else:
            lo = mid
    return hi


def covering_radius(widths, shape) -> float:
    """Covering radius of the cell centres of a uniform grid with ``shape`` cells on a box with
    sides ``widths``: half the diagonal of a cell."""
    return float(np.linalg.norm(np.asarray(widths, float) / np.asarray(shape, float)) / 2)


def _grid_points(X: Box, shape):
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    axes = [a + (np.arange(k) + 0.5) * (b - a) / k for a, b, k in zip(lo, hi, shape)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(lo))


def _shape(k, n):
    s = np.broadcast_to(np.asarray(k, int), (n,)).copy()
    if np.any(s < 1):
        raise ValueError("need at least one cell per axis")
    return tuple(int(v) for v in s)


# ---------------------------------------------------------------- the model
@dataclass(eq=False)
class SampledSymbolicModel:
    """Symbolic model and its fitted relation (:func:`build_sampled_model`).

    ``points`` (M, n): cell centres; ``inputs`` (k, m); ``successor`` (M, k): the cell of the
    centre's successor, -1 when it leaves X; ``P``, ``gamma``, ``rho_tilde``; ``rho`` =
    :math:`\\tilde\\rho/(1-\\gamma)`; ``margin``: the margin m on the samples; ``radius``: the
    covering radius (grid) or :math:`\\kappa^{-1}(\\zeta)` (i.i.d.); ``lipschitz``:
    :math:`L_\\varphi` of the chosen program; ``beta``: 0 for a grid."""

    points: np.ndarray
    inputs: np.ndarray
    successor: np.ndarray
    domain: Box
    shape: tuple
    P: np.ndarray
    gamma: float
    rho_tilde: float
    margin: float
    radius: float
    lipschitz: float
    L_f: float
    sampling: str
    n_samples: int
    beta: float
    zeta: float
    p_max: float
    n_programs: int
    all_inputs: bool = False
    lipschitz_certified: bool = True
    tried: list = field(default_factory=list, repr=False)

    @property
    def rho(self) -> float:
        """Level of the relation :math:`\\{V \\le \\rho\\}`."""
        return self.rho_tilde / (1.0 - self.gamma)

    @property
    def eps(self) -> float:
        """Precision of the relation (Euclidean distance of related states)."""
        return float(math.sqrt(self.rho / np.linalg.eigvalsh(self.P)[0]))

    @property
    def n_states(self) -> int:
        """Number of symbolic states (cells)."""
        return len(self.points)

    @property
    def n_inputs(self) -> int:
        """Number of symbolic inputs."""
        return len(self.inputs)

    @property
    def n_simulations(self) -> int:
        """Runs of the unknown step map: each sample and each centre, once per input."""
        return (self.n_samples + self.n_states) * self.n_inputs

    def value(self, x, q) -> np.ndarray:
        """:math:`V(x - c_q)` (rows of ``x``, one cell index each or one for all)."""
        return _Quadratic(self.P).value(np.atleast_2d(np.asarray(x, float)) - self.points[q])

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        """The model as the shared finite contract (one successor per enabled pair)."""
        return DeterministicTransitions(self.successor)

    def relation(self) -> Relation:
        """:math:`R = \\{(x, q) : V(x - c_q) \\le \\rho\\}`: an approximate alternating
        simulation, symbolic model on the left, input ``p`` answered by ``inputs[p]``;
        for as long as the state stays in X; two-sided when the caller states (``all_inputs``)
        that ``inputs`` are all inputs of the system and no step leaves X (the source's
        setting, :math:`f : X \\times U \\to X`)."""
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(self.eps),
            witness=BallWitness(self.points, math.sqrt(self.rho), P=self.P),
            interface=InputPoints(self.inputs),
            two_sided=bool(self.all_inputs and np.all(self.successor >= 0)),
        )

    def as_abstraction(self, system):
        """The record view (:func:`ddma.core.guarantee._views.lattice_as_abstraction`)."""
        from ..core.guarantee._views import lattice_as_abstraction

        return lattice_as_abstraction(
            self, system, points=self.points, inputs=self.inputs,
            name="ddma.sampled_bisimulation",
            parameters={"cells": list(self.shape), "sampling": self.sampling,
                        "n_samples": int(self.n_samples), "beta": float(self.beta),
                        "gamma": float(self.gamma), "eps": self.eps},
        )  # fmt: skip

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0091)."""
        a = [
            Assumption(
                "step_lipschitz",
                "for each input, ||f(x, u) - f(x', u)|| <= L_f ||x - x'|| (Euclidean) on X",
                parameters={"L_f": float(self.L_f)},
                certified=self.lipschitz_certified,
            ),
            Assumption("deterministic", "the system has no disturbance and is observed exactly"),
            Assumption(
                "domain",
                "the relation is claimed for concrete states in X; a successor outside X is "
                "still within the bound, but its own successors are not covered (the safety "
                "synthesis keeps related states in X)",
            ),
            Assumption(
                "rounding",
                f"floating-point rounding, and the solver's choice of P within {LP_TOL:g} of the "
                "optimum, are not certified",
                certified=False,
            ),
        ]
        if self.sampling == "iid":
            a.append(
                Assumption(
                    "uniform_iid_samples",
                    "the samples are independent and uniform on X, and the fitted program has "
                    "one optimiser (or ties are broken by minimising a fixed strictly convex "
                    "function, which the solver does not do)",
                    parameters={"N": int(self.n_samples), "zeta": float(self.zeta)},
                    source=Citation(MESL, "Assumption 2.1, Thm. 4.1"),
                )
            )
        how = "(6)" if self.sampling == "iid" else "(8)"
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=tuple(a),
            confidence=1.0 - self.beta,
            sources=(
                Citation(LF, "Def. 3.1, Thm. 3.3, Sec. 4, Thm. 5.1"),
                Citation(SURVEY, f"Thm. 2, {how}"),
                *((Citation(LAV, "Lemma 5.2"), Citation(MESL, "Thm. 4.1, Prop. 3.8"))
                  if self.sampling == "iid" else ()),
            ),
            results=("R-0091",),
            note="quadratic function without constant term, margin put on the samples and the "
            "precision minimised; ddma's [elementary] steps, R-0091",
        )  # fmt: skip


def _fit(S, gamma, p_max, margin, half, pool, stop=np.inf, max_rounds=300):
    """Least rho_tilde for one (gamma, p_max): (P, rho_tilde). ``pool``: list of (d, d+)
    arrays, the pairs found so far; shared by all programs and extended here. Returns None
    once the value of a relaxed program shows that rho / lambda_min(P) > ``stop``."""
    n = S.x.shape[1]
    pairs = _pairs(n)
    z = len(pairs)
    off = [k for k, (i, j) in enumerate(pairs) if i != j]
    # variables: entries of P (upper triangle), t >= |off-diagonal|, rho_tilde
    nv = z + len(off) + 1
    rows, rhs = [], []
    for t, k in enumerate(off):
        for s in (1.0, -1.0):
            r = np.zeros(nv)
            r[k], r[z + t] = s, -1.0
            rows.append(r)
            rhs.append(0.0)
    for i in range(n):  # 1 <= P_ii - sum |P_ij|, P_ii + sum |P_ij| <= p_max (Gershgorin)
        r = np.zeros(nv)
        for t, k in enumerate(off):
            if i in pairs[k]:
                r[z + t] = 1.0
        up, dn = r.copy(), r.copy()
        up[pairs.index((i, i))], dn[pairs.index((i, i))] = 1.0, -1.0
        rows += [up, dn]
        rhs += [p_max, -1.0]
    proto = _Quadratic(np.eye(n))
    # V <= rho on each cell: at its vertices, since V is convex and even
    E = np.array(list(itertools.product((1.0, -1.0), repeat=n)))[: 2 ** (n - 1)] * half
    F = proto.features(E)
    cell_rows = np.hstack([F, np.zeros((len(E), len(off))), np.full((len(E), 1), -1 / (1 - gamma))])
    A0 = np.vstack([np.array(rows), cell_rows])
    b0 = np.concatenate([rhs, np.zeros(len(E))])

    def pair_rows(d, dp):
        G = proto.features(dp) - gamma * proto.features(d)
        return np.hstack([G, np.zeros((len(G), len(off))), -np.ones((len(G), 1))])

    A = [A0] + [pair_rows(*w) for w in pool]
    b = [b0] + [np.full(len(w[0]), -margin) for w in pool]
    bounds = [(None, None)] * z + [(0, None)] * (len(off) + 1)
    cost = np.zeros(nv)
    cost[-1] = 1.0
    for _ in range(max_rounds):
        y = _linprog(cost, np.vstack(A), np.concatenate(b), bounds)
        if (y[-1] - LP_TOL) / (1 - gamma) / p_max > stop:  # lambda_min(P) <= p_max
            return None
        P = np.zeros((n, n))
        for k, (i, j) in enumerate(pairs):
            P[i, j] = P[j, i] = y[k]
        V = _Quadratic(P)
        level = y[-1] - margin
        v = S.violations(V, gamma, level + LP_TOL)
        if not v:
            # every sample is at most level + LP_TOL (just checked); the margin grows with the
            # largest eigenvalue, which the solver keeps below p_max only up to its tolerance
            up = max(1.0, float(np.linalg.eigvalsh(P)[-1]) / p_max)
            cell = (1 - gamma) * float(V.value(E).max())
            return P, max(level + LP_TOL + margin * up, cell, 0.0)
        w = S.pair(v)
        pool.append(w)
        A.append(pair_rows(*w))
        b.append(np.full(len(v), -margin))
    raise RuntimeError("the cutting planes did not converge")


def build_sampled_model(
    step: Callable,
    X: Box,
    inputs,
    cells,
    L_f: float,
    *,
    sampling: str = "grid",
    samples: Any = None,
    beta: float = 0.01,
    rng: np.random.Generator | None = None,
    gammas=GAMMAS,
    p_max=P_MAX,
    all_inputs: bool = False,
    lipschitz_certified: bool = True,
    max_pairs: float = 5e7,
) -> SampledSymbolicModel:
    """Build the symbolic model and fit its relation from runs of the unknown map.

    ``step(X, u) -> X+``: the map to sample (rows of states, one input). ``inputs``: shape (k,
    n_u), one row per input; ``cells``: cells per axis; ``L_f``: Euclidean Lipschitz constant
    of ``step`` in the state, on X, for every input. ``samples``: samples per axis for
    ``sampling="grid"`` (default 4 x cells), number N for ``"iid"`` (default 10,000, drawn
    uniformly with ``rng``); each is run once per input. ``gammas``, ``p_max``: the finite
    lists of :math:`\\gamma` and :math:`\\bar p`; the best precision is kept (for ``"iid"`` the
    confidence is split over all of them). ``all_inputs``: ``inputs`` is the whole input set of
    the system and no step leaves X (the source's :math:`f : X \\times U \\to X`); then the
    relation is two-sided. See the module for the method and R-0091 for the proof."""
    if sampling not in ("grid", "iid"):
        raise ValueError("sampling must be 'grid' or 'iid'")
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
        raise ValueError("X must be a bounded box with interior")
    if not (np.isfinite(L_f) and L_f >= 0):
        raise ValueError("L_f must be a finite non-negative number")
    gammas = tuple(float(g) for g in np.atleast_1d(gammas))
    ps = tuple(float(p) for p in np.atleast_1d(p_max))
    if not gammas or any(not 0 < g < 1 for g in gammas):
        raise ValueError("every gamma must lie in (0, 1)")
    if not ps or any(p < 1 for p in ps):
        raise ValueError("every p_max must be at least 1")
    n, a = len(lo), hi - lo
    shape = _shape(cells, n)
    U = np.asarray(inputs, float)
    if U.ndim != 2 or not U.size:
        raise ValueError("inputs must have shape (k, n_u): one row per input")
    c = _grid_points(X, shape)
    programs = [(g, p) for g in gammas for p in ps]
    zeta = 0.0
    if sampling == "grid":
        sshape = _shape(4 * np.array(shape) if samples is None else samples, n)
        n_s, beta = int(np.prod(sshape)), 0.0
        radius = covering_radius(a, sshape)
    else:
        n_s = 10_000 if samples is None else int(samples)
        zeta = violation_level(n_s, beta, n * (n + 1) // 2 + 1, len(programs))
        radius = iid_radius(zeta, a)
    if n_s * float(len(U)) > max_pairs:
        raise ValueError(f"{n_s} samples x {len(U)} inputs exceeds max_pairs = {max_pairs:g}")
    if n_s / BLOCK * float(np.prod(shape)) > MAX_BLOCK_CELLS:
        raise ValueError(
            f"{n_s} samples and {int(np.prod(shape))} cells need too much memory: take fewer "
            f"(samples / {BLOCK} x cells at most {MAX_BLOCK_CELLS:g})"
        )
    if sampling == "grid":
        xs = _grid_points(X, sshape)
    else:
        if rng is None:
            raise ValueError("sampling='iid' needs a random generator rng")
        xs = lo + a * rng.random((n_s, n))
    succ = np.empty((len(c), len(U)), np.int64)
    xp = np.empty((n_s, len(U), n))
    for p, u in enumerate(U):
        succ[:, p] = _cell_index(np.asarray(step(c, u), float).reshape(-1, n), lo, a, shape)
        xp[:, p] = np.asarray(step(xs, u), float).reshape(-1, n)
    if not np.all(np.isfinite(xp)):
        raise ValueError("the step map returned non-finite successors")
    if not np.any(succ >= 0):
        raise ValueError("every centre leaves X under every input")
    S = _Samples(xs, xp, c, succ)
    half = a / np.array(shape) / 2
    D = float(np.linalg.norm(a - half))  # farthest state from a cell centre
    Dp = L_f * D + float(np.linalg.norm(half))
    best, tried = None, []
    q, p = np.nonzero(succ >= 0)
    pick = np.linspace(0, len(q) - 1, min(200, len(q))).astype(int)
    pool = [S.pair([(0.0, i % n_s, q[k], p[k]) for i, k in enumerate(pick)])]
    for g, p in programs:
        L = 2 * p * (L_f * Dp + g * D)
        fit = _fit(S, g, p, L * radius, half, pool, best[0] if best else np.inf)
        if fit is None:
            tried.append((g, p, math.inf))
            continue
        P, rt = fit
        score = rt / (1 - g) / np.linalg.eigvalsh(P)[0]
        tried.append((g, p, float(math.sqrt(score))))
        if best is None or score < best[0]:
            best = (score, P, g, rt, L, p)
    _, P, g, rt, L, p = best
    return SampledSymbolicModel(
        c, U, succ, X, shape, P, g, rt, L * radius, radius, L, float(L_f), sampling, n_s,
        float(beta), float(zeta), p, len(programs), bool(all_inputs),
        bool(lipschitz_certified), tried,
    )  # fmt: skip


def _cell_index(x, lo, a, shape):
    """Flat index of the cell holding each row (faces of X included), -1 outside X."""
    s = np.array(shape)
    k = np.floor((x - lo) / a * s).astype(np.int64)
    inside = np.all((x >= lo) & (x <= lo + a), axis=1)
    k = np.clip(k, 0, s - 1)
    return np.where(inside, np.ravel_multi_index(tuple(k.T), shape), -1)


# ---------------------------------------------------------------- safety
@dataclass(eq=False)
class SampledSafetyController:
    """The maximal safety controller of a :class:`SampledSymbolicModel`, refined through its
    relation: :meth:`contains` is :math:`\\{x : \\exists q \\text{ winning}, V(x - c_q) \\le
    \\rho\\}`, :meth:`safe_input` an allowed input of the closest such cell."""

    model: SampledSymbolicModel
    safe: Box
    winning: np.ndarray
    allowed: np.ndarray
    iterations: int

    def __post_init__(self):
        self._win = np.flatnonzero(self.winning)
        self._first = np.argmax(self.allowed[self._win], axis=1)

    def _witness(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        out = np.full(len(x), -1, np.int64)
        if not len(self._win):
            return out
        c, V = self.model.points[self._win], _Quadratic(self.model.P)
        step = max(1, 4_000_000 // len(c))
        for a in range(0, len(x), step):
            v = V.value(x[a : a + step, None] - c[None])
            k = np.argmin(v, axis=1)
            ok = v[np.arange(len(k)), k] <= self.model.rho
            out[a : a + step][ok] = k[ok]
        return out

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is related to a winning cell."""
        return self._witness(x) >= 0

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x``: an allowed input (NaN where none)."""
        k = self._witness(x)
        has = k >= 0
        u = np.full((len(k), self.model.inputs.shape[1]), np.nan)
        u[has] = self.model.inputs[self._first[k[has]]]
        return u, has

    def safe_input(self, x) -> np.ndarray:
        """An allowed input at each row of ``x`` (NaN where none)."""
        return self.safe_inputs(x)[0]

    def __call__(self, x):
        return self.safe_input(x)

    @property
    def n_winning(self) -> int:
        """Number of winning cells."""
        return int(len(self._win))

    @property
    def guarantee(self) -> Guarantee:
        """Safety of ``safe`` from :meth:`contains`, depending on the relation's guarantee."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(Citation(TABUADA, "Thm. 6.6"), Citation(LF, "Thm. 3.3")),
            depends_on=(self.model.guarantee,),
            results=("R-0091",),
            note="static refinement: the closest winning cell gives the input, the successor is "
            "related to that cell's winning successor, and related states lie in the safe box "
            "[elementary, R-0091]",
        )


def safety_controller(model: SampledSymbolicModel, safe: Box) -> SampledSafetyController:
    """The maximal safety controller of ``model`` for the cells whose related states all lie
    in ``safe`` and in X (Tabuada 2009, Thm. 6.6 on the finite model)."""
    r = math.sqrt(model.rho) * np.sqrt(np.diag(np.linalg.inv(model.P)))
    lo = np.maximum(np.asarray(safe.lo, float), np.asarray(model.domain.lo, float))
    hi = np.minimum(np.asarray(safe.hi, float), np.asarray(model.domain.hi, float))
    W = np.all((model.points - r >= lo) & (model.points + r <= hi), axis=1)
    ask_carry_over("safety", model)
    res = model.finite_transitions().safety(W)
    return SampledSafetyController(model, safe, res.winning, res.allowed, res.iterations)
