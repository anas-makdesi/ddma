"""Finite Markov decision processes of an unknown random system, with a stochastic bisimulation
function found from sampled data (Lavaei, Soudjani, Frazzoli and Zamani 2023).

Catalogue #86 of ddma's abstraction plan (wave 9, roadmap M4.17). The system
:math:`x^+ = f(x, u, \\varsigma)` is unknown, but it can be run from chosen states. The finite
model starts every step at a cell centre and rounds the next state to the centre of its cell.
A function :math:`S(x, \\hat x)` that grows little on average, a *stochastic bisimulation
function* (SBF), bounds the probability that the system and the model get far apart.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`c_q` [:math:`\\hat x`]: centre of cell :math:`q`, half-widths :math:`h`;
  :math:`u_p` [:math:`\\nu`]; :math:`\\Pi` [:math:`\\Pi_x`]: rounding to the centre of a cell;
  the model is :math:`\\hat x^+ = \\Pi(f(\\hat x, u, \\varsigma))` ((2.3)).
- :math:`S(d) = d^\\top P d`, :math:`d = x - c_q`; :math:`\\kappa, c`:
  :math:`E[S(x^+ - \\hat x^+)] \\le \\kappa S(x - \\hat x) + c` (the source's (3.2) has
  :math:`\\kappa = 1` and :math:`c = \\psi`); :math:`\\varepsilon`: the gap;
  :math:`T`: number of steps [:math:`\\mathcal T`]; :math:`\\beta`: 1 - confidence.
- :math:`M`: number of noise samples; :math:`A`, :math:`L_e`: a matrix and a constant with
  :math:`\\|r(x) - r(x')\\| \\le L_e \\|x - x'\\|` for the rest :math:`r(x) = f(x, u,
  \\varsigma) - A x`.

What the source gives and what ddma builds (theory register R-0129)
-------------------------------------------------------------------

The source fits :math:`S` with a constant term by a scenario program. The function printed in
its case study proves nothing: the constant alone makes the bound on the probability larger than 1.
The gap 0.7 is also larger than the distance of any state to the border of the safe set. The
formulas are in :func:`source_noise_samples`, :func:`source_transition_samples` and
:func:`source_gap_bound` (sample sizes and Lipschitz constants are those of
:mod:`ddma.methods.sampled_bisimulation`), for the reproduction.

ddma keeps the idea (same noise in system and model, a quadratic function, data only) and changes
four things (:func:`fit_random_model`):

1. no constant term, and the inequality is asked only where :math:`S < \\varepsilon^2`, which is
   all the bound needs. :math:`\\kappa` may be larger than 1, for systems whose runs move apart;
2. the noise is **added**, :math:`f(x, u, \\varsigma) = f_0(x, u) + \\varsigma`, the setting of the
   source's Lemmas 9.1 and 9.2. Two runs with the same noise then differ by
   :math:`f_0(x, u) - f_0(c_q, u)` exactly, and noise enters :math:`x^+ - \\hat x^+` only through
   the rounding error, which is bounded by :math:`h`. One run per state and input is enough, and
   the noise has to be sampled at a single state;
3. the averages have one confidence for all cells and inputs together (the source counts the
   confidence of one of them);
4. every state is covered by the cell of a sample, without a scenario argument.

The transition probabilities are intervals from the same noise samples (Clopper and Pearson 1934).
:meth:`SampledRandomModel.control` finds the controller for staying in a set, or reaching one, and
subtracts the probability of a gap. The model state has to be carried along at run time
(:class:`GapController`), which needs two extra runs of the simulator per step.

:func:`gaussian_markov_model` is the source's second way to get the finite model (Sec. 6.2, a
Gaussian with estimated mean and standard deviation). It has no guarantee.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.capability import has
from ..core.certificate.supermartingale import LargestOutput
from ..core.finite_model.finite_stochastic import (
    IntervalTransitions,
    MarkovTransitions,
    ProbabilityResult,
)
from ..core.geometry.sets import FiniteSet
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, RelationHolds, SatisfiedWithProbability
from ..core.relation.relations import Distance, Precision, Relation, SameInput
from ..core.system.noise import BoxProbability, BoxProbabilityRange, GaussianNoise, clopper_pearson
from ..core.system.statespace import identity_output
from ..core.system.stochastic import StochasticSystem
from ..core.system.timedomain import TimeScope
from .approximate_bisimulation import LevelSetWitness
from .sampled_bisimulation import _cell_index, _grid_points, _shape
from .stochastic_neural_simulation import run_bound

__all__ = [
    "GapController",
    "SampledRandomModel",
    "centred_jacobian",
    "fit_random_model",
    "gap_probability",
    "gaussian_markov_model",
    "repeatable_step",
    "source_gap_bound",
    "source_noise_samples",
    "source_transition_samples",
]

LSFZ = "lavaei2023constructing"
KAPPAS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.2, 1.35, 1.5)
ROUNDING = 1e-12  # relative, added to computed constants
_PAIRS = 200_000  # (sample, cell) pairs handled at once


# ---------------------------------------------------------------- the source's formulas
def source_noise_samples(variance: float, beta: float, mu: float) -> int:
    """Lemma 4.2 of the source: :math:`M \\ge Q / (\\beta_1 \\mu^2)` noise samples keep one
    average within :math:`\\mu` with probability :math:`1 - \\beta_1` (Chebyshev), :math:`Q` a bound
    on the variance. The source uses it for all states, cells and inputs together, which needs
    :math:`\\beta_1` divided by their number (R-0129, item 6)."""
    if not (variance >= 0 and 0 < beta <= 1 and mu > 0):
        raise ValueError("need variance >= 0, 0 < beta <= 1 and mu > 0")
    return max(1, math.ceil(variance / (beta * mu**2) * (1 - ROUNDING)))


def source_transition_samples(error: float, beta: float) -> int:
    """Lemma 6.1 of the source: :math:`G \\ge 1 / (4 \\bar\\beta \\bar\\epsilon^2)` samples keep one
    estimated transition probability within :math:`\\bar\\epsilon` with probability
    :math:`1 - \\bar\\beta`."""
    if not (0 < error <= 1 and 0 < beta < 1):
        raise ValueError("need 0 < error <= 1 and 0 < beta < 1")
    return math.ceil(1 / (4 * beta * error**2) * (1 - ROUNDING))


def source_gap_bound(s0: float, psi: float, alpha: float, epsilon: float, steps: int) -> float:
    """Theorem 3.4 of the source, not cut off at 1: :math:`(S(a, \\hat a) + \\psi T) /
    (\\alpha \\varepsilon^2)` bounds the probability that the states get :math:`\\varepsilon` or
    more apart within ``steps`` steps. A value of 1 or more says nothing."""
    if not (s0 >= 0 and psi >= 0 and alpha > 0 and epsilon > 0 and steps >= 0):
        raise ValueError("need s0, psi, steps >= 0 and alpha, epsilon > 0")
    return float((s0 + psi * steps) / (alpha * epsilon**2))


# ---------------------------------------------------------------- the bound over a run
def gap_probability(v0, level: float, kappa: float, c: float, steps: int):
    """A bound on :math:`\\Pr[\\max_{t \\le T} V_t \\ge \\ell]` when :math:`V_t \\ge 0` and
    :math:`E[V_{t+1} \\mid \\text{past}] \\le \\kappa V_t + c` while :math:`V_t < \\ell`, for any
    :math:`\\kappa > 0`: :func:`~ddma.methods.stochastic_neural_simulation.run_bound` for
    :math:`\\kappa \\le 1`, and :math:`(\\kappa^T v_0 + c \\sum_{i<T} \\kappa^i) / \\ell` for
    :math:`\\kappa > 1` (`xue2025finitetime`, Thm. 1; R-0129, item 2). ``v0`` may be an array."""
    if kappa <= 1:
        return run_bound(v0, level, kappa, c, steps)
    v0 = np.asarray(v0, float)
    if not (np.all(v0 >= 0) and np.isfinite(level) and level > 0):
        raise ValueError("v0 must be >= 0 and the level positive and finite")
    if not (np.isfinite(kappa) and np.isfinite(c) and c >= 0):
        raise ValueError("kappa and c must be finite and c >= 0")
    if steps != int(steps) or steps < 0:
        raise ValueError("steps must be a whole number >= 0")
    with np.errstate(over="ignore", invalid="ignore"):
        grow = np.float64(kappa) ** int(steps)
        out = (grow * v0 + c * (grow - 1) / (kappa - 1)) / level
    out = np.where(np.isfinite(out), np.minimum(out, 1.0), 1.0)
    out = np.where(v0 >= level, 1.0, out)
    return out if out.ndim else float(out)


# ---------------------------------------------------------------- access to the system
def repeatable_step(system, rng: np.random.Generator, draws: int) -> Callable:
    """``step(X, u, z)`` for a :class:`~ddma.core.StochasticSystem`: rows of states, one input, and
    the number ``z`` of a noise value (one for all rows, or one per row). The same ``z`` gives the
    same noise in every run. ``draws`` values are drawn from the system's law with ``rng``.
    Refused: a worst-case disturbance or measurement noise beside the random noise (the method
    has no place for them), next states that are clipped to a box, and a law that is itself known
    only from samples (drawing from the samples is not drawing from the law)."""
    _check_system(system)
    if not has(system.law, BoxProbability) and has(system.law, BoxProbabilityRange):
        raise TypeError(
            "the law is known only from samples: use one of them per number z, each once"
        )
    noise = np.asarray(system.law.sample(rng, int(draws)), float)

    def step(X, u, z):
        X = np.atleast_2d(np.asarray(X, float))
        U = np.tile(np.atleast_1d(np.asarray(u, float)), (len(X), 1))
        s = noise[np.broadcast_to(np.asarray(z, np.int64), (len(X),))]
        return system.step(X, U, noise=s)

    return step


def _check_system(system) -> None:
    if system.n_w:
        raise ValueError("the method covers random noise only, not a worst-case disturbance")
    if system.measurement_noise is not None:
        raise ValueError("the method needs states measured without error")
    form = system.noise_form
    if form is not None and form.clip_to is not None:
        raise ValueError("next states clipped to a box are not a state plus noise")


def centred_jacobian(J_lo, J_hi) -> tuple:
    """``(A, L_e)`` from bounds on the state Jacobian over X: the midpoint matrix and
    :math:`\\|(J_{hi} - J_{lo}) / 2\\|_2`, a Lipschitz constant of :math:`f_0(x, u) - A x`
    [elementary: a matrix with entries at most those of a non-negative one in absolute value has
    no larger spectral norm]."""
    lo, hi = np.atleast_2d(np.asarray(J_lo, float)), np.atleast_2d(np.asarray(J_hi, float))
    if lo.shape != hi.shape or not np.all(lo <= hi):
        raise ValueError("need J_lo <= J_hi of one shape")
    return (lo + hi) / 2, float(np.linalg.norm((hi - lo) / 2, 2) * (1 + ROUNDING))


# ---------------------------------------------------------------- averages of the rounding error
def _deviation(var, width, n: int, delta: float):
    """Maurer and Pontil 2009, Thm. 4: the mean of a variable with values in an interval of length
    ``width`` is at most this above the average of ``n`` samples with sample variance ``var``,
    with probability at least 1 - ``delta``."""
    L = math.log(2.0 / delta)
    return np.sqrt(2.0 * np.maximum(var, 0.0) * L / n) + 7.0 * width * L / (3.0 * (n - 1))


@dataclass(eq=False)
class _Rounding:
    """Averages over the noise, per (cell, input), of 1, s and s s' where the model stays in X
    (s the rounding error), with error bounds that hold for all of them together; and how often
    each cell was hit."""

    m0: np.ndarray  # (K, J), upper bound
    m1: np.ndarray  # (K, J, n)
    e1: np.ndarray  # (K, J), 2-norm of the errors of m1
    m2: np.ndarray  # (K, J, n, n)
    e2: np.ndarray  # (K, J), sum of the errors of m2
    ptr: np.ndarray  # per pair, the cells that the smallest box around the noise samples meets
    idx: np.ndarray
    hits: np.ndarray
    out: np.ndarray  # (K J,), samples that leave X
    can_leave: np.ndarray  # (K J,), whether that box, moved to the next state, sticks out of X


def _rounding(Y, w, lo, a, shape, beta: float, A, L_e: float) -> _Rounding:
    """``Y`` (K, J, n): next states of the centres under the reference noise; ``w`` (M, n): noise
    minus the reference noise."""
    K, J, n = Y.shape
    M, size = len(w), np.array(shape)
    side = a / size
    h = side / 2
    m0, m1 = np.empty((K, J)), np.empty((K, J, n))
    m2, v1, v2 = np.empty((K, J, n, n)), np.empty((K, J, n)), np.empty((K, J, n, n))
    flat = Y.reshape(-1, n)

    def axis_cells(y):
        """Cell numbers per axis, upper faces of X included; -1 and the number of cells mark
        the two sides outside X."""
        k = np.clip(np.floor((y - lo) / a * size), -1, size).astype(np.int64)
        k = np.where((k == size) & (y <= lo + a), size - 1, k)
        return np.where(y < lo, -1, k)

    first, last = axis_cells(flat + w.min(0)), axis_cells(flat + w.max(0))
    can_leave = np.any((first < 0) | (last >= size), 1)
    first, last = np.maximum(first, 0), np.minimum(last, size - 1)
    span = np.maximum(last - first + 1, 0)
    wide = np.maximum(span.max(0), 1)  # window of cells kept per pair
    stride = np.array([int(np.prod(wide[k + 1 :])) for k in range(n)])
    window = np.stack(np.unravel_index(np.arange(np.prod(wide)), wide), -1)
    n_w = len(window)
    ptr, idx, hits, out = [np.zeros(1, np.int64)], [], [], np.empty(K * J, np.int64)
    # a next state this close to a border (in cells) may be rounded to either side of it
    # (the terms A x and e(x) of a coordinate can be large and cancel, so their size counts too)
    size_x = np.maximum(np.abs(lo), np.abs(lo + a))
    size_of = np.abs(lo) + a + np.abs(w).max(0) + np.abs(Y).max((0, 1))
    size_of += np.abs(A) @ size_x + L_e * size_x.max() * np.linalg.norm(size_x / size_x.max())
    near = 64 * np.finfo(float).eps * (1 + size_of / side)
    if not np.all(near < 0.5):  # also when it is not a number
        raise ValueError(
            "rounding is as large as a cell: shift or scale the states, or take larger cells"
        )
    block = max(1, 200_000 // M)  # small enough for the processor's cache
    for b in range(0, K * J, block):
        Yb = flat[b : b + block]
        B = len(Yb)
        inside, code, s = np.ones((B, M), bool), n_w * np.arange(B)[:, None], []
        border, surely_out = np.zeros((B, M), bool), np.zeros((B, M), bool)
        for i in range(n):  # one axis at a time
            y = Yb[:, i, None] + w[None, :, i]
            v = (y - lo[i]) / a[i] * size[i]
            k = np.floor(v)
            v -= k
            low, high = v < near[i], v > 1 - near[i]
            border |= (low & (k >= 0) & (k <= size[i])) | (high & (k >= -1) & (k < size[i]))
            surely_out |= ((k < 0) & ~((k == -1) & high)) | (
                (k >= size[i]) & ~((k == size[i]) & low)
            )
            k[(k == size[i]) & (y <= lo[i] + a[i])] = size[i] - 1
            inside &= (k >= 0) & (k < size[i])
            code = code + (k - first[b : b + B, i, None]) * stride[i]
            s.append(y - (lo[i] + (k + 0.5) * side[i]))
        if np.any(np.count_nonzero(border & ~surely_out, axis=1) > 1):
            raise ValueError(
                "several next states of a cell centre lie on a border between cells, where "
                "rounding decides the cell: use another number of cells, or a slightly different X "
                "if they lie on its outer faces (if the states are large numbers: shift or scale "
                "them, or give A so that L_e is smaller)"
            )
        s = [v * inside for v in s]
        at = np.unravel_index(np.arange(b, b + B), (K, J))
        m0[at] = inside.mean(1)
        for i in range(n):
            m1[(*at, i)] = s[i].mean(1)
            for j in range(i, n):
                ss = s[i] * s[j]
                m2[(*at, i, j)] = m2[(*at, j, i)] = mean = ss.mean(1)
                v2[(*at, i, j)] = v2[(*at, j, i)] = np.sum(ss * ss, 1) / M - mean**2
                if i == j:
                    v1[(*at, i)] = mean - m1[(*at, i)] ** 2
        out[b : b + B] = M - inside.sum(1)
        count = np.bincount(code[inside].astype(np.int64), minlength=B * n_w).reshape(B, n_w)
        real = np.all(window[None] < span[b : b + B, None], -1)
        r, c = np.nonzero(real)
        idx.append(np.ravel_multi_index(tuple((first[b + r] + window[c]).T), shape))
        hits.append(count[r, c])
        ptr.append(ptr[-1][-1] + np.cumsum(real.sum(1)))
    # one-sided events: 1 for m0, two per entry of m1 and of the upper triangle of m2
    delta = beta / (K * J * (1 + 2 * n + n * (n + 1)))
    fix = M / (M - 1)  # unbiased sample variance
    width2 = 2 * np.outer(h, h)
    width2[np.diag_indices(n)] = h**2
    up = _deviation(fix * m0 * (1 - m0), 1.0, M, delta)
    d1 = _deviation(fix * v1, 2 * h, M, delta)
    d2 = _deviation(fix * v2, width2, M, delta)
    return _Rounding(
        np.minimum(m0 + up, 1.0), m1, np.linalg.norm(d1, axis=-1), m2, d2.sum((-1, -2)),
        np.concatenate(ptr), np.concatenate(idx), np.concatenate(hits), out, can_leave,
    )  # fmt: skip


def _intervals(R: _Rounding, K: int, J: int, M: int, n: int, beta: float) -> IntervalTransitions:
    """Intervals that hold for all cells, inputs and next cells together (R-0129, item 4). State K
    stands for leaving X and for noise beyond every sample; no input is enabled there."""
    tail_beta, rest = 0.2 * beta, 0.8 * beta
    # each coordinate of the noise lies beyond its largest (smallest) sample at most this often
    tail = 2 * n * -math.expm1(math.log(tail_beta / (2 * n)) / M)
    each = rest / ((K + 1) * K * J)  # every cell, and the outside, as if all were looked at
    lo, hi = clopper_pearson(R.hits, M, each)
    out = np.where(R.can_leave, clopper_pearson(R.out, M, each)[1], 0.0) + tail
    at = R.ptr[1:]
    ptr = R.ptr + np.arange(len(R.ptr))
    ptr = np.r_[ptr, np.full(J, ptr[-1])]
    return IntervalTransitions(
        J, ptr, np.insert(R.idx, at, K), np.insert(lo, at, 0.0),
        np.insert(hi, at, np.minimum(out, 1.0)),
    )  # fmt: skip


# ---------------------------------------------------------------- the inequality
class _Inequality:
    """E[S(x+ - c+); model stays in X] <= kappa S(x - c_q) + c for every x in X with
    ||x - c_q|| < epsilon, every cell q and input p (R-0129, item 3)."""

    def __init__(self, xs, Ys, r, centers, Y0, R, A, L_e, epsilon):
        self.xs, self.Ys, self.r = xs, Ys, r
        self.c, self.Y0, self.R = centers, Y0, R
        self.A, self.eps = A, epsilon
        n = xs.shape[1]
        self.corners = np.array(list(itertools.product((-1.0, 1.0), repeat=n))) * r
        self.rho = float(np.linalg.norm(r))
        self.eL = L_e * self.rho
        self.near = list(self._near())

    def _near(self):
        """(samples, cells) whose sample cell comes closer than epsilon to the centre."""
        step = max(1, 4_000_000 // len(self.c))
        for b in range(0, len(self.xs), step):
            d = np.abs(self.xs[b : b + step, None] - self.c[None]) - self.r
            i, q = np.nonzero(np.sum(np.maximum(d, 0.0) ** 2, -1) < self.eps**2)
            for k in range(0, len(i), _PAIRS):
                yield (i[k : k + _PAIRS] + b).astype(np.int32), q[k : k + _PAIRS].astype(np.int32)

    @property
    def n_pairs(self) -> int:
        return sum(len(i) for i, _ in self.near)

    def constants(self, P, kappas):
        """The least c for each kappa, proven for this P."""
        P = np.asarray(P, float)
        big = float(np.linalg.eigvalsh(P)[-1]) * (1 + ROUNDING)
        kappas = np.asarray(kappas, float)
        quad = np.array([
            max(0.0, float(np.linalg.eigvalsh(self.A.T @ P @ self.A - k * P)[-1])) for k in kappas
        ]) * self.rho**2  # fmt: skip
        c = np.full(len(kappas), -np.inf)
        PA, eL, R = P @ self.A, self.eL, self.R
        for i, q in self.near:
            d = self.xs[i] - self.c[q]
            dP = d @ P
            S = np.sum(dP * d, -1)
            for p in range(self.Ys.shape[1]):
                g = self.Ys[i, p] - self.Y0[q, p]
                m0, m1, e1 = R.m0[q, p], R.m1[q, p], R.e1[q, p]
                gP, m1P = g @ P, m1 @ P
                fixed = m0 * np.sum(gP * g, -1) + np.sum(R.m2[q, p] * P, (-1, -2))
                fixed += big * (R.e2[q, p] + eL**2)
                for t in self.corners:
                    a = g + self.A @ t
                    v = fixed + 2 * m0 * (g @ (PA @ t)) + 2 * np.sum(a * m1P, -1)
                    v += 2 * big * eL * np.linalg.norm(m0[:, None] * a + m1, axis=-1)
                    v += 2 * big * (np.linalg.norm(a, axis=-1) + eL) * e1
                    low = S + 2 * dP @ t
                    for j, kap in enumerate(kappas):
                        c[j] = max(c[j], float(np.max(v - kap * low)))
        size = big * (self.eps + np.linalg.norm(self.corners[0]) + 1.0) ** 2
        return np.maximum(c + quad, 0.0) + ROUNDING * size


def _shapes(A):
    """Matrices to try for P, smallest eigenvalue 1: the identity, and the solutions of
    P - A' P A / k = I for some k above the squared spectral radius of A, for which the linear part
    alone satisfies S(A d) <= k S(d)."""
    n = len(A)
    yield np.eye(n)
    r2 = max(float(np.max(np.abs(np.linalg.eigvals(A)))), 1e-3 * float(np.linalg.norm(A, 2))) ** 2
    for extra in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
        k = (1 + extra) * r2
        if not k > 0:
            return
        P = np.linalg.solve(np.eye(n * n) - np.kron(A.T, A.T) / k, np.eye(n).ravel()).reshape(n, n)
        P = (P + P.T) / 2
        w = np.linalg.eigvalsh(P)
        if not w[0] > 0 or w[-1] < 1.02 * w[0]:  # as good as the identity
            continue
        yield P / w[0]


# ---------------------------------------------------------------- the model
@dataclass(frozen=True, eq=False)
class SampledRandomModel:
    """Finite model of a random system and what the data prove about it (:func:`fit_random_model`).

    ``points`` (K, n): cell centres; ``inputs`` (J, m); ``transitions``: intervals of the
    transition probabilities, state ``K`` stands for leaving X and for noise beyond every sample;
    ``P``, ``rates``: pairs :math:`(\\kappa, c)` with :math:`E[S(x^+ - \\hat x^+)] \\le
    \\kappa S + c` where :math:`S < \\ell` (``level``), counted while the model stays in X;
    ``epsilon``: the gap; ``beta``: 1 - confidence of everything together; ``runs``: runs of the
    unknown system."""

    points: np.ndarray
    inputs: np.ndarray
    domain: Box
    shape: tuple
    transitions: IntervalTransitions
    P: np.ndarray
    level: float
    rates: tuple
    epsilon: float
    beta: float
    A: np.ndarray
    L_e: float
    runs: int
    noise_samples: int

    @property
    def n_states(self) -> int:
        """Number of cells."""
        return len(self.points)

    def cell(self, x) -> np.ndarray:
        """The cell of each row of ``x``, -1 outside X."""
        lo, hi = np.asarray(self.domain.lo, float), np.asarray(self.domain.hi, float)
        return _cell_index(np.atleast_2d(np.asarray(x, float)), lo, hi - lo, self.shape)

    def value(self, x, q) -> np.ndarray:
        """:math:`S(x - c_q)` for rows of ``x`` and one cell index each."""
        d = np.atleast_2d(np.asarray(x, float)) - self.points[q]
        return np.sum((d @ self.P) * d, -1)

    def gap(self, v0, steps: int):
        """A bound on the probability that the gap reaches ``epsilon`` within ``steps`` steps,
        from :math:`S(x_0 - \\hat x_0) = v_0`, the best over ``rates`` (R-0129, items 1 and 2).
        It counts until the model leaves X or the system does, the step at which the system leaves
        included."""
        return np.min([gap_probability(v0, self.level, k, c, steps) for k, c in self.rates], axis=0)

    def worst_start(self) -> float:
        """The largest :math:`S(x - c_q)` over the states of a cell."""
        w = np.asarray(self.domain.hi, float) - np.asarray(self.domain.lo, float)
        h = w / np.array(self.shape) / 2
        E = np.array(list(itertools.product((1.0, -1.0), repeat=len(h)))) * h
        return float(np.max(np.sum((E @ self.P) * E, -1)) * (1 + ROUNDING))

    def _assumptions(self) -> tuple:
        return (
            Assumption(
                "added_noise",
                "f(x, u, noise) = f0(x, u) + noise, the noise independent over time (compared at "
                "some of the runs only)",
                certified=False,
            ),
            Assumption(
                "residual_lipschitz",
                "||f0(x, u) - A x - (f0(x', u) - A x')|| <= L_e ||x - x'|| on X, every input "
                "(random pairs of the runs do not contradict it)",
                parameters={"L_e": float(self.L_e), "A": self.A},
                certified=False,
            ),
            Assumption(
                "repeatable_simulator",
                "the simulator has the f0 of the system, gives the same noise for the same number, "
                "and its noise values 1, 2, ... are independent draws from the law of the "
                "system's noise, independent of the runs that are to be controlled",
                certified=False,
            ),
            Assumption("rounding", "floating-point rounding is not certified", certified=False),
        )

    def rounded_system(self, system: StochasticSystem) -> StochasticSystem:
        """The finite model as a system on the states of ``system``, on the same noise: every step
        starts at the centre of the cell and its result is rounded to the centre of a cell. Outside
        X nothing is rounded."""

        _check_system(system)
        if system.output_map is not None and system.output_map is not identity_output:
            raise ValueError("the gap is one between states: the system must output its state")

        def rounded(x):
            q = self.cell(x)
            return np.where((q >= 0)[:, None], self.points[np.maximum(q, 0)], x)

        def dynamics(x, u, w, s):
            return rounded(system.step(rounded(x), u, noise=s))

        inputs = FiniteSet(self.inputs) if self.inputs.shape[1] else system.input_space
        return StochasticSystem(
            dynamics, system.state_space, inputs, noise=system.noise,
            output_space=system.output_space, time=system.time, name="rounded to cells",
        )  # fmt: skip

    def as_abstraction(self, system: StochasticSystem, steps: int, v0: float | None = None):
        """The :class:`~ddma.core.Abstraction` of ``system``, the system the runs came from: the
        relation ``stochastic_simulation_function`` with precision ``(epsilon, delta)`` for runs of
        ``steps`` steps and starts with :math:`S \\le` ``v0`` (default: every state with its own
        cell). The abstract system is :meth:`rounded_system`; the interval model ``transitions``
        encloses its probabilities. The outputs of ``system`` have to be its states."""
        abstract = self.rounded_system(system)
        v0 = self.worst_start() if v0 is None else float(v0)
        delta = float(self.gap(v0, steps))
        if not delta < 1:
            raise ValueError("the model says nothing for so many steps and such starts")
        relation = Relation(
            "stochastic_simulation_function",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(self.epsilon, delta),
            witness=LevelSetWitness(_Gap(self.P), v0),
            interface=SameInput(),
        )
        scope = TimeScope("steps", system.time.period)
        sources = (
            Citation(LSFZ, "Def. 3.1, Thm. 3.4 (corrected, R-0129)"),
            Citation("lavaei2019compositional", "Thm. 3.6"),
            Citation("xue2025finitetime", "Thm. 1"),
            Citation("maurer2009empirical", "Thm. 4"),
        )
        end = float(steps) * (system.time.period or 1.0)
        gap = Guarantee(
            LargestOutput(self.epsilon, delta, end, "2-norm of the gap between the states"),
            assumptions=(
                Assumption(
                    "inside_the_sets",
                    "counted until the system or the model leaves the set X of the cells, which "
                    "may be smaller than the state set",
                    certified=False,
                ),
                *self._assumptions(),
            ),
            confidence=1.0 - self.beta,
            sources=sources,
            results=("R-0129",),
            time_scope=scope,
            status="new_unproven",
        )  # fmt: skip
        holds = Guarantee(
            RelationHolds(relation), confidence=1.0 - self.beta, depends_on=(gap,),
            sources=sources, results=("R-0129",), time_scope=scope,
            note=f"for runs of {int(steps)} steps",
        )  # fmt: skip
        method = Method(
            "ddma.sampled_random_bisimulation",
            sources=(Citation(LSFZ, "Secs. 2.4, 4, 6.1 (corrected, R-0129)"),),
            parameters={"cells": list(self.shape), "epsilon": self.epsilon, "steps": int(steps),
                        "noise_samples": self.noise_samples, "beta": self.beta},
        )  # fmt: skip
        return Abstraction(system, abstract, relation, (holds, gap), method)

    def _inside(self, S) -> np.ndarray:
        """Cells for which every state with S < level lies in the box ``S``."""
        r = np.sqrt(self.level * np.diag(np.linalg.inv(self.P))) * (1 + ROUNDING)
        lo, hi = np.asarray(S.lo, float), np.asarray(S.hi, float)
        return np.r_[np.all((self.points - r >= lo) & (self.points + r <= hi), 1), False]

    def control(self, safe: Box, steps: int, target: Box | None = None) -> GapController:
        """The best controller of the finite model for staying in ``safe`` for ``steps`` steps,
        or for reaching ``target`` within ``steps`` steps and staying in ``safe`` until then.
        Both boxes are shrunk by the gap, and ``safe`` has to lie in X."""
        if np.any(np.asarray(safe.lo) < self.domain.lo) or np.any(
            np.asarray(safe.hi) > self.domain.hi
        ):
            raise ValueError("the safe set must lie in the state set X")
        ok = self._inside(safe)
        if target is None:
            res = self.transitions.safety_probability(ok, steps)
        else:
            res = self.transitions.reach_avoid_probability(self._inside(target), ~ok, steps)
        return GapController(self, safe, target, int(steps), res)


@dataclass(frozen=True, eq=False)
class _Gap:
    """S as a function of the two states."""

    P: np.ndarray

    def value(self, x_c, x_a) -> float:
        d = np.ravel(np.asarray(x_c, float)) - np.ravel(np.asarray(x_a, float))
        return float(d @ self.P @ d)

    def to_dict(self) -> dict:
        return {"type": "quadratic_gap", "P": self.P.tolist()}


@dataclass(frozen=True, eq=False)
class GapController:
    """A controller found on the finite model, with its guarantee for the system
    (:meth:`SampledRandomModel.control`; R-0129, item 5).

    It reads the state :math:`\\hat x` of the *model*, which has to follow the system on the same
    noise: :math:`\\hat x^+ = \\Pi(x^+ - g)`, where :math:`g = f(x, u, z) - f(\\hat x, u, z)`
    comes from two runs of the simulator with any one noise value. Reading the cell of :math:`x`
    instead, as we read the source's case study, is not covered by the guarantee."""

    model: SampledRandomModel
    safe: Box
    target: Box | None
    steps: int
    result: ProbabilityResult

    def probability(self, x0) -> np.ndarray:
        """Lower bound on the probability of success from each row of ``x0``, the model starting
        in the cell of ``x0`` (0 outside X)."""
        x0 = np.atleast_2d(np.asarray(x0, float))
        q = self.model.cell(x0)
        out = np.zeros(len(x0))
        on = q >= 0
        gap = self.model.gap(self.model.value(x0[on], q[on]), self.steps)
        out[on] = np.maximum(self.result.lower[q[on]] - gap, 0.0)
        return out

    def next_cell(self, x_next, x, q: int, u, twin: Callable, z: int = 0) -> int:
        """The next model state, from the measured next state and two runs of the simulator
        ``twin(X, u, z)``; -1 when the model leaves X."""
        pair = np.vstack([np.ravel(x), self.model.points[q]])
        y = np.asarray(twin(pair, u, z), float)
        return int(self.model.cell(np.ravel(x_next) - (y[0] - y[1]))[0])

    def run(self, x0, plant: Callable, twin: Callable):
        """One closed-loop run: ``plant(X, u)`` is the real system (one row), ``twin`` its
        simulator with repeatable noise. Returns ``(states, inputs, cells)``; it stops early when
        the target is reached or the model leaves X."""
        x = np.ravel(np.asarray(x0, float))
        q = int(self.model.cell(x)[0])
        X, U, C = [x], [], [q]
        for t in range(self.steps):
            p = int(self.result.policy[t, q]) if q >= 0 else -1
            if p < 0:
                break
            u = self.model.inputs[p]
            x_next = np.ravel(np.asarray(plant(x[None], u), float))
            q = self.next_cell(x_next, x, q, u, twin)
            x = x_next
            X.append(x)
            U.append(u)
            C.append(q)
        return np.array(X), np.array(U), np.array(C)

    def guarantee(self, x0) -> Guarantee:
        """The claim for one start: success with at least :meth:`probability`."""
        m, p = self.model, float(self.probability(x0)[0])
        return Guarantee(
            SatisfiedWithProbability("safety" if self.target is None else "reach-avoid", p,
                                     self.steps),
            assumptions=m._assumptions(),
            confidence=1.0 - m.beta,
            sources=(
                Citation(LSFZ, "Defs. 2.1, 3.1, Thm. 3.4, Sec. 6.1 (corrected, R-0129)"),
                Citation("lavaei2019compositional", "Thm. 3.6"),
                Citation("xue2025finitetime", "Thm. 1"),
                Citation("maurer2009empirical", "Thm. 4"),
                Citation("clopper1934use", "the interval"),
            ),
            results=("R-0129",),
            status="new_unproven",
            note="elementary steps of ddma, not reviewed by a person yet",
        )  # fmt: skip


def fit_random_model(
    step: Callable,
    X: Box,
    inputs,
    cells,
    epsilon: float,
    steps: int,
    *,
    L_e: float,
    A=None,
    samples=None,
    noise_samples: int = 20_000,
    beta: float = 0.01,
    kappas=KAPPAS,
    P=None,
) -> SampledRandomModel:
    """Build the finite model and its function S from runs of the unknown system.

    ``step(X, u, z) -> X+``: rows of states, one input, the number ``z`` of a noise value (one for
    all rows, or one per row); the same number gives the same noise (:func:`repeatable_step`). The
    numbers 0 to ``noise_samples`` are used. ``cells``, ``samples``: per axis
    (``samples`` default: ``cells``); ``epsilon``: the gap to bound; ``steps``: the number
    of steps the function is fitted for (the
    model can be asked for others). ``A``, ``L_e``: :math:`f_0(x, u) - A x` has the Euclidean
    Lipschitz constant ``L_e`` on X for every input; without ``A`` this is the Lipschitz constant
    of the system itself, which gives much weaker bounds (:func:`centred_jacobian`). ``beta`` is
    split evenly between the averages and the transition probabilities. ``P``: the matrix
    of S; by default the identity and some solutions of Lyapunov equations for ``A`` are tried, and
    the one with the smallest bound over ``steps`` steps is kept (every one of them is proven).

    Runs of the system: (samples + cells) x inputs + noise_samples + 48 for a comparison that
    refuses a system whose noise is not added."""
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
        raise ValueError("X must be a bounded box with interior")
    n, a = len(lo), hi - lo
    U = np.asarray(inputs, float)
    if U.ndim != 2 or not len(U) or not np.all(np.isfinite(U)):
        raise ValueError(
            "inputs must have shape (k, n_u): one row per input (one empty row for none)"
        )
    A = np.zeros((n, n)) if A is None else np.asarray(A, float)
    if A.shape != (n, n) or not np.all(np.isfinite(A)):
        raise ValueError(f"A must be a finite ({n}, {n}) matrix")
    if not (np.isfinite(L_e) and L_e >= 0):
        raise ValueError("L_e must be a finite non-negative number")
    if not (np.isfinite(epsilon) and epsilon > 0):
        raise ValueError("epsilon must be positive and finite")
    if not 0 < beta < 1:
        raise ValueError("beta must lie in (0, 1)")
    if steps != int(steps) or steps < 1:
        raise ValueError("steps must be a whole number >= 1")
    if P is not None:
        P = np.asarray(P, float)
        if P.shape != (n, n) or not np.all(np.isfinite(P)) or not np.allclose(P, P.T, 1e-9, 0):
            raise ValueError(f"P must be a finite symmetric ({n}, {n}) matrix")
        P = (P + P.T) / 2
        if not np.linalg.eigvalsh(P)[0] > 0:
            raise ValueError("P must be positive definite")
    kappas = tuple(sorted(float(k) for k in np.atleast_1d(kappas)))
    if not kappas or not all(0 < k < np.inf for k in kappas):
        raise ValueError("every kappa must be positive and finite")
    M, steps = int(noise_samples), int(steps)
    if M < 2:
        raise ValueError("need at least 2 noise samples")
    shape = _shape(cells, n)
    fine = _shape(shape if samples is None else samples, n)
    centers, xs = _grid_points(X, shape), _grid_points(X, fine)
    K, J = len(centers), len(U)

    def runs(x, u, z):
        y = np.asarray(step(x, u, z), float).reshape(-1, n)
        if len(y) != len(x) or not np.all(np.isfinite(y)):
            raise ValueError("the system must return one finite next state per row")
        return y

    Y0 = np.stack([runs(centers, u, 0) for u in U], 1)
    Ys = Y0 if fine == shape else np.stack([runs(xs, u, 0) for u in U], 1)
    base = centers[K // 2]
    w = runs(np.tile(base, (M, 1)), U[0], np.arange(1, M + 1)) - Y0[K // 2, 0]
    _check_added_noise(runs, xs, Ys, U, w)
    _check_residual(xs, Ys, A, L_e)
    R = _rounding(Y0, w, lo, a, shape, beta / 2, A, float(L_e))
    ineq = _Inequality(xs, Ys, a / np.array(fine) / 2, centers, Y0, R, A, float(L_e), epsilon)

    h = a / np.array(shape) / 2
    corners = np.array(list(itertools.product((1.0, -1.0), repeat=n))) * h

    def bound(P, c):
        """The bound for the worst start (then the same not cut off at 1), and the level."""
        level = epsilon**2 * float(np.linalg.eigvalsh(P)[0]) * (1 - ROUNDING)
        s0 = float(np.max(np.sum((corners @ P) * corners, -1)))
        with np.errstate(over="ignore", invalid="ignore"):
            raw = [(k**steps * s0 + ck * (steps if k == 1 else (k**steps - 1) / (k - 1))) / level
                   for k, ck in zip(np.array(kappas), c)]  # fmt: skip
        best = min(gap_probability(s0, level, k, ck, steps) for k, ck in zip(kappas, c))
        return (best, float(np.nanmin([*raw, np.inf]))), level

    best = None
    for Q in _shapes(A) if P is None else (P,):
        c = ineq.constants(Q, kappas)
        raw, level = bound(Q, c)
        if best is None or raw < best[0]:
            best = raw, level, Q, c
    _, level, P, c = best

    return SampledRandomModel(
        centers, U, X, shape, _intervals(R, K, J, M, n, beta / 2), P, level,
        tuple((k, float(ck)) for k, ck in zip(kappas, c)), float(epsilon), float(beta), A,
        float(L_e), (len(xs) * (fine != shape) + K) * J + M + 48, M,
    )  # fmt: skip


def _check_added_noise(runs, xs, Ys, U, w):
    """Refuse a system whose noise is not simply added, at 48 runs."""
    rng = np.random.default_rng(0)
    for _ in range(6):
        i, p = rng.integers(len(xs), size=8), int(rng.integers(len(U)))
        z = rng.integers(1, len(w) + 1, size=8)
        diff = runs(xs[i], U[p], z) - Ys[i, p]
        size = 1.0 + np.abs(Ys[i, p]).max() + np.abs(w).max()
        if not np.all(np.abs(diff - w[z - 1]) <= 1e-9 * size):
            raise ValueError("the noise is not added to the next state, or it is not repeatable")


def _check_residual(xs, Ys, A, L_e):
    """Refuse constants that the runs contradict (random pairs and neighbours)."""
    rng = np.random.default_rng(1)
    m = len(xs)
    i = rng.integers(m, size=4000)
    j = np.where(np.arange(4000) % 2, rng.integers(m, size=4000), (i + 1) % m)
    d = xs[i] - xs[j]
    e = Ys[i] - Ys[j] - (d @ A.T)[:, None]
    room = L_e * np.linalg.norm(d, axis=-1)[:, None] + 1e-9 * (1 + np.abs(Ys).max())
    if not np.all(np.linalg.norm(e, axis=-1) <= room):
        raise ValueError("the runs contradict the constant L_e (with this matrix A)")


# ---------------------------------------------------------------- the source's Sec. 6.2
def gaussian_markov_model(mean, std, X: Box, cells) -> MarkovTransitions:
    """The finite model of the source's Sec. 6.2: Gaussian next states with the estimated ``mean``
    and ``std`` (K, J, n) for each cell and input, and the probability of each cell under them. The
    last state stands for leaving X and has no input. No guarantee is attached: the source gives
    none."""
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    if mean.ndim != 3 or mean.shape != std.shape or not np.all(std > 0):
        raise ValueError("mean and std must have shape (cells, inputs, n), with std > 0")
    K, J, n = mean.shape
    shape = _shape(cells, n)
    if int(np.prod(shape)) != K:
        raise ValueError("one row of mean per cell is needed")
    w = np.asarray(X.hi, float) - np.asarray(X.lo, float)
    c, h = _grid_points(X, shape), w / np.array(shape) / 2
    law = GaussianNoise(0.0, std=np.ones(n))
    ptr, idx, prob = [np.zeros(1, np.int64)], [], []
    m, s = mean.reshape(-1, n), std.reshape(-1, n)
    for b in range(0, K * J, 2000):
        p = np.asarray(law.box_probability(c - h, c + h, m[b : b + 2000], s[b : b + 2000]))
        p[p < 1e-15] = 0.0
        p = np.column_stack([p, np.maximum(1.0 - p.sum(1), 0.0)])
        p /= p.sum(1, keepdims=True)
        r, q = np.nonzero(p)
        ptr.append(ptr[-1][-1] + np.cumsum(np.bincount(r, minlength=len(p))))
        idx.append(q)
        prob.append(p[r, q])
    ptr = np.concatenate(ptr)
    ptr = np.r_[ptr, np.full(J, ptr[-1])]
    return MarkovTransitions(J, ptr, np.concatenate(idx), np.concatenate(prob))
