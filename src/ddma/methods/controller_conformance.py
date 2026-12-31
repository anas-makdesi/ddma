"""Do two controllers of the same plant behave almost the same? ((L, eps)-conformance)

A plant :math:`x^+ = A x + B u` runs once with the controller :math:`K_1` and once with
:math:`K_2`, for example a neural network and the same network after more training. The runs
drift apart because of two things: the controllers differ, and from step 1 on they read
different states. :math:`K_1, K_2` are :math:`(L, \\varepsilon)`-*conformant* on a set
:math:`D` when ([habeeb2024approximate], Def. 2)

.. math:: \\|K_1(x_1) - K_2(x_2)\\|_1 \\le L \\|x_1 - x_2\\|_1 + \\varepsilon
   \\qquad \\text{for all } x_1, x_2 \\in D,

and then, from one start state, the runs are at step :math:`k` at most
:math:`\\Delta_k = \\|B\\| \\varepsilon (1 + h + \\dots + h^{k-1})` apart, with
:math:`h = \\|A\\| + \\|B\\| L` (Thm. 1; :func:`deviation_bound`). All norms are the one-norm.

**Condition left out in the source.** Theorem 1 uses the inequality along both runs, so both must
stay in :math:`D` (up to step :math:`k - 1`). The source checks the inequality on a box and applies
the bound to 600 steps without checking this. Here :func:`compare_closed_loops` checks it, from
the runs of the first loop alone (R-0222, item 2), and gives a bound only as far as it holds.

**Finding L and eps.** :func:`conformance_gap` computes the smallest :math:`\\varepsilon` for a
given :math:`L`,

.. math:: \\varepsilon^*(L) = \\max_{x_1, x_2 \\in D}
   \\|K_1(x_1) - K_2(x_2)\\|_1 - L \\|x_1 - x_2\\|_1 ,

between two bounds, by splitting boxes (branch and bound). The source instead merges both networks
into one (:func:`merge_networks`, Sec. V-B) and asks an outside tool about given
:math:`(L, \\varepsilon)`. Two things make the search here cheap [elementary]: the two networks only
meet in the last step, so each one is bounded on boxes of its own :math:`n` inputs, never on boxes
of all :math:`2n`, and one bound serves many pairs of boxes; and for affine bounds of the networks
the maximum over a pair of boxes, with the term :math:`-L \\|x_1 - x_2\\|_1`, is computed exactly.

**Which L?** Once :math:`L` is a Lipschitz constant of one of the controllers,
:math:`\\varepsilon^*(L)` is the largest difference on *equal* inputs, the smallest value possible
(R-0223, item 2). Below that it also counts how much one controller varies over :math:`D`. The best
bound :math:`\\Delta_k` can lie at a small, a large or a middle :math:`L`: :func:`best_bound` tries
several.

Rounding: ordinary floating point, not outward rounded.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..core.geometry.sets import Box
from .neural_network import NeuralNetwork

__all__ = [
    "ConformanceGap",
    "conformance_gap",
    "conformance_gaps",
    "append_layers",
    "merge_networks",
    "deviation_bound",
    "BestBound",
    "best_bound",
    "LoopComparison",
    "compare_closed_loops",
    "as_abstraction",
]

SOURCE = "habeeb2024approximate"
ENUMERATED = 3  # outputs up to which every combination of signs is tried


# ------------------------------------------------------------------------------ the gap


@dataclass(frozen=True, eq=False)
class ConformanceGap:
    """Result of :func:`conformance_gap`: ``lower <= eps*(L) <= upper``.

    The controllers are :math:`(L, \\varepsilon)`-conformant on the box for every
    :math:`\\varepsilon \\ge` ``upper``, and not for any :math:`\\varepsilon <` ``lower``: the
    inputs ``x1, x2`` attain ``lower``. ``delta``, ``gamma``: the distance of these inputs and of
    the two outputs. ``pairs``: pairs of boxes examined, ``boxes``: boxes on which a network was
    bounded."""

    L: float
    lower: float
    upper: float
    x1: np.ndarray
    x2: np.ndarray
    delta: float
    gamma: float
    domain: Box
    pairs: int
    boxes: int

    def conformant(self, eps: float) -> bool | None:
        """Def. 2 of [habeeb2024approximate] for this ``L``: True (proven), False (``x1, x2``
        violate it) or None (``eps`` lies between the bounds)."""
        if eps >= self.upper:
            return True
        return False if eps < self.lower else None


class _Tree:
    """Boxes of one network's inputs, each with affine bounds of the network, split on demand."""

    def __init__(self, net, lo, hi, chunk):
        self.net, self.chunk = net, chunk
        self.width = np.where(hi > lo, hi - lo, 1.0)
        n, m = net.n_in, net.n_out
        self.lo, self.hi = np.zeros((0, n)), np.zeros((0, n))
        self.A_lo, self.A_hi = np.zeros((0, m, n)), np.zeros((0, m, n))
        self.b_lo, self.b_hi = np.zeros((0, m)), np.zeros((0, m))
        self.child = np.zeros(0, int)  # index of the first of two children, -1: none
        self._add(lo[None], hi[None])

    def _add(self, lo, hi):
        parts = [
            self.net.linear_bounds(lo[i : i + self.chunk], hi[i : i + self.chunk])
            for i in range(0, len(lo), self.chunk)
        ]
        first = len(self.lo)
        self.lo, self.hi = np.concatenate([self.lo, lo]), np.concatenate([self.hi, hi])
        for a in ("A_lo", "b_lo", "A_hi", "b_hi"):
            setattr(self, a, np.concatenate([getattr(self, a), *(getattr(p, a) for p in parts)]))
        self.child = np.concatenate([self.child, np.full(len(lo), -1)])
        return first

    def children(self, i):
        """First child of each box ``i``; boxes without children are split first."""
        new = np.unique(i[self.child[i] < 0])
        if new.size:
            lo, hi = self.lo[new], self.hi[new]
            # the axis along which the network varies most, and never a very thin one
            rate = np.abs(self.A_lo[new]).sum(1) + np.abs(self.A_hi[new]).sum(1)
            share = (hi - lo) / self.width
            top = rate.max(axis=1, keepdims=True)
            score = share * (0.1 + rate / np.where(top > 0, top, 1.0))
            ax = score.argmax(axis=1)
            row = np.arange(len(new))
            mid = 0.5 * (lo[row, ax] + hi[row, ax])
            left, right = hi.copy(), lo.copy()
            left[row, ax] = right[row, ax] = mid
            both = np.stack([lo, right], 1).reshape(-1, lo.shape[1])
            tops = np.stack([left, hi], 1).reshape(-1, lo.shape[1])
            self.child[new] = self._add(both, tops) + 2 * np.arange(len(new))
        return self.child[i]


def _pair_bounds(T1, T2, i, j, L):
    """Largest value of ``|N1(x1) - N2(x2)|_1 - L |x1 - x2|_1`` over pairs of boxes, with the
    networks replaced by their affine bounds: ``(bound, x1, x2)``, the maximiser included.

    For fixed signs of the outputs the function is a sum over the axes of
    ``p s + q t - L |s - t|`` with s, t in two intervals: concave and piecewise affine, so its
    maximum is at a corner of the rectangle or where the line s = t leaves it [elementary]."""
    m = T1.net.n_out
    lo1, hi1, lo2, hi2 = T1.lo[i], T1.hi[i], T2.lo[j], T2.hi[j]
    r1, r2 = 0.5 * (hi1 - lo1), 0.5 * (hi2 - lo2)
    # y = N1 - N2 <= up1 - low2 and -y <= up2 - low1
    if m <= ENUMERATED:
        signs = np.array(list(itertools.product((1.0, 0.0), repeat=m)))
        plus = np.broadcast_to(signs[:, None], (len(signs), len(i), m))
        minus, const = 1.0 - plus, np.zeros((len(signs), len(i)))
    else:  # the chord above |y| on the range of y
        s1, s2 = np.abs(T1.A_hi[i]).sum(-1), np.abs(T1.A_lo[i]).sum(-1)
        t1, t2 = np.abs(T2.A_hi[j]).sum(-1), np.abs(T2.A_lo[j]).sum(-1)
        u = T1.b_hi[i] + s1 - T2.b_lo[j] + t2
        lo = T1.b_lo[i] - s2 - T2.b_hi[j] - t1
        mixed = (lo < 0) & (u > 0)
        w = np.where(mixed, u - lo, 1.0)
        slope = np.where(mixed, (u + lo) / w, np.where(u > 0, 1.0, -1.0))
        plus, minus = np.maximum(slope, 0.0)[None], np.maximum(-slope, 0.0)[None]
        const = np.where(mixed, -2.0 * u * lo / w, 0.0).sum(-1)[None]
    c = (
        const
        + (plus * (T1.b_hi[i] - T2.b_lo[j])).sum(-1)
        + (minus * (T2.b_hi[j] - T1.b_lo[i])).sum(-1)
    )
    # coefficients on [-1, 1], one row per axis
    P = np.einsum("skm,kmn->skn", plus, T1.A_hi[i]) - np.einsum("skm,kmn->skn", minus, T1.A_lo[i])
    Q = np.einsum("skm,kmn->skn", minus, T2.A_hi[j]) - np.einsum("skm,kmn->skn", plus, T2.A_lo[j])
    d_lo, d_hi = np.maximum(lo1, lo2), np.minimum(hi1, hi2)
    meet = d_lo <= d_hi
    S = np.stack([lo1, lo1, hi1, hi1, d_lo, d_hi])
    T = np.stack([lo2, hi2, lo2, hi2, d_lo, d_hi])
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(r1 > 0, (S - 0.5 * (lo1 + hi1)) / r1, 0.0)
        t = np.where(r2 > 0, (T - 0.5 * (lo2 + hi2)) / r2, 0.0)
    val = P[:, None] * s + Q[:, None] * t - L * np.abs(S - T)
    val[:, 4:] = np.where(meet, val[:, 4:], -np.inf)
    best = val.argmax(axis=1)  # (signs, pairs, axes)
    total = c + np.take_along_axis(val, best[:, None], 1)[:, 0].sum(-1)
    k = total.argmax(axis=0)
    row = np.arange(len(i))
    at = best[k, row]
    ax = np.arange(S.shape[2])
    return total[k, row], S[at, row[:, None], ax], T[at, row[:, None], ax]


def _values(N1, N2, x1, x2, L):
    gamma = np.abs(N1(x1) - N2(x2)).sum(axis=1)
    delta = np.abs(x1 - x2).sum(axis=1)
    return gamma - L * delta, delta, gamma


def _domain(domain, n):
    if not isinstance(domain, Box):
        domain = Box(*domain)
    lo, hi = np.asarray(domain.lo, float).reshape(-1), np.asarray(domain.hi, float).reshape(-1)
    if lo.size != n or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError(f"the domain must be a bounded box with {n} coordinates")
    return domain, lo, hi


def _check_pair(N1, N2):
    if (N1.n_in, N1.n_out) != (N2.n_in, N2.n_out):
        raise ValueError("the controllers must have the same numbers of inputs and outputs")


def conformance_gap(
    N1: NeuralNetwork,
    N2: NeuralNetwork,
    L: float,
    domain,
    *,
    tol: float = 1e-3,
    eps: float | None = None,
    max_pairs: int = 2_000_000,
    batch: int = 4096,
    chunk: int = 256,
    _trees=None,
) -> ConformanceGap:
    """The smallest :math:`\\varepsilon` for which ``N1`` and ``N2`` are
    :math:`(L, \\varepsilon)`-conformant on ``domain``, between two proven bounds (module docstring;
    Def. 2 of [habeeb2024approximate]).

    Parameters
    ----------
    N1, N2 : networks with ReLU, leaky ReLU, tanh or sigmoid layers; a single layer is an affine
        controller.
    L : :math:`\\ge 0`.
    domain : a bounded :class:`~ddma.core.Box`, or ``(lo, hi)``; both inputs range over it.
    tol : the search stops when the bounds are this close.
    eps : stop as soon as it is decided whether the pair is :math:`(L, \\varepsilon)`-conformant
        for this value, the question of the source.
    max_pairs : the search also stops after this many pairs of boxes; the bounds are valid then
        too, only further apart.
    """
    _check_pair(N1, N2)
    L = float(L)
    if not (np.isfinite(L) and L >= 0):
        raise ValueError("L must be a finite number >= 0")
    if not tol > 0:
        raise ValueError("tol must be positive")
    domain, lo, hi = _domain(domain, N1.n_in)
    if _trees is None:
        _trees = _Tree(N1, lo, hi, chunk), _Tree(N2, lo, hi, chunk)
    T1, T2 = _trees
    i = j = np.zeros(1, int)
    up, x1, x2 = _pair_bounds(T1, T2, i, j, L)
    low, best, pairs = -np.inf, None, 1

    def improve(x1, x2):
        nonlocal low, best
        v, delta, gamma = _values(N1, N2, x1, x2, L)
        k = int(v.argmax())
        if v[k] > low:
            low = float(v[k])
            best = (x1[k].copy(), x2[k].copy(), float(delta[k]), float(gamma[k]))

    improve(x1, x2)
    # what the dropped pairs may still reach; they are dropped only when this is good enough
    closed = -np.inf
    while True:
        keep = up > low + tol
        if eps is not None:
            keep &= up > eps
        if np.any(~keep):
            closed = max(closed, float(up[~keep].max()))
        i, j, up = i[keep], j[keep], up[keep]
        if not i.size or pairs >= max_pairs or (eps is not None and low > eps):
            break
        take = np.argpartition(-up, batch - 1)[:batch] if i.size > batch else np.arange(i.size)
        rest = np.ones(i.size, bool)
        rest[take] = False
        a, b = i[take], j[take]
        # split the box whose network is known less well
        g1 = (T1.b_hi[a] - T1.b_lo[a]).sum(1) + np.abs(T1.A_hi[a] - T1.A_lo[a]).sum((1, 2))
        g2 = (T2.b_hi[b] - T2.b_lo[b]).sum(1) + np.abs(T2.A_hi[b] - T2.A_lo[b]).sum((1, 2))
        if N1.n_out > ENUMERATED:  # the chord is as loose as the outputs vary over both boxes
            g1 += 0.5 * (np.abs(T1.A_hi[a]) + np.abs(T1.A_lo[a])).sum((1, 2))
            g2 += 0.5 * (np.abs(T2.A_hi[b]) + np.abs(T2.A_lo[b])).sum((1, 2))
        w1 = ((T1.hi[a] - T1.lo[a]) / T1.width).max(1)
        w2 = ((T2.hi[b] - T2.lo[b]) / T2.width).max(1)
        first = np.where(np.isclose(g1, g2, rtol=1e-9, atol=1e-12), w1 >= w2, g1 > g2)
        ci = T1.children(a[first])
        cj = T2.children(b[~first])
        ni = np.concatenate([ci, ci + 1, a[~first], a[~first]])
        nj = np.concatenate([b[first], b[first], cj, cj + 1])
        old = np.concatenate([up[take][first]] * 2 + [up[take][~first]] * 2)
        new, x1, x2 = _pair_bounds(T1, T2, ni, nj, L)
        improve(x1, x2)
        pairs += ni.size
        i, j = np.concatenate([i[rest], ni]), np.concatenate([j[rest], nj])
        up = np.concatenate([up[rest], np.minimum(new, old)])
    upper = max(low, closed, float(up.max()) if up.size else -np.inf)
    return ConformanceGap(L, low, upper, *best, domain, pairs, len(T1.lo) + len(T2.lo))


def conformance_gaps(N1, N2, L, domain, *, chunk: int = 256, **options) -> tuple:
    """:func:`conformance_gap` for every value in ``L``. The boxes on which the networks were
    bounded are kept from one value to the next, so this is faster than separate calls; ``boxes``
    of a result counts all boxes so far."""
    _check_pair(N1, N2)
    domain, lo, hi = _domain(domain, N1.n_in)
    trees = _Tree(N1, lo, hi, chunk), _Tree(N2, lo, hi, chunk)
    return tuple(conformance_gap(N1, N2, v, domain, _trees=trees, **options) for v in L)


# --------------------------------------------------------------- the source's network


def append_layers(N: NeuralNetwork, r: int) -> NeuralNetwork:
    """The same function with ``r`` more hidden layers, inserted before the output layer (Def. 6
    and App. B of [habeeb2024approximate]). Each copies the last hidden layer: its values are
    :math:`\\ge 0`, and a ReLU leaves these unchanged. The networks of a merge need equal depth."""
    r = int(r)
    if r < 0:
        raise ValueError("r must be >= 0")
    if not r:
        return N
    _relu_only(N)
    q = N.hidden[-1]
    return NeuralNetwork(
        [*N.weights[:-1], *[np.eye(q)] * r, N.weights[-1]],
        [*N.biases[:-1], *[np.zeros(q)] * r, N.biases[-1]],
    )


def _relu_only(N):
    if N.activation != "relu" or N.slope or not N.hidden:
        raise ValueError("this construction needs ReLU networks with a hidden layer")


def _stack(P, Q):
    """Block-diagonal matrix of two."""
    out = np.zeros((P.shape[0] + Q.shape[0], P.shape[1] + Q.shape[1]))
    out[: P.shape[0], : P.shape[1]] = P
    out[P.shape[0] :, P.shape[1] :] = Q
    return out


def merge_networks(
    N1: NeuralNetwork, N2: NeuralNetwork, *, relu_outputs: bool = False
) -> NeuralNetwork:
    """One ReLU network with input :math:`(x_1, x_2)` and output
    :math:`(\\|x_1 - x_2\\|_1, \\|N_1(x_1) - N_2(x_2)\\|_1)` ([habeeb2024approximate], Sec. V-B
    and App. C), so that a verification tool for networks can check conformance.

    ``relu_outputs=True`` is the source's construction. It puts a ReLU on the output nodes of both
    networks and so compares :math:`\\max(N_1, 0)` with :math:`\\max(N_2, 0)`: right for networks
    without negative outputs, and wrong for negative outputs of networks that end in a linear
    layer. The default subtracts the linear outputs first, which needs one layer less
    [elementary]. The shallower network is brought to equal depth by :func:`append_layers`."""
    _check_pair(N1, N2)
    _relu_only(N1)
    _relu_only(N2)
    depth = max(len(N1.hidden), len(N2.hidden))
    N1, N2 = (append_layers(N, depth - len(N.hidden)) for N in (N1, N2))
    n, m = N1.n_in, N1.n_out

    diff = np.hstack([np.eye(n), -np.eye(n)])
    W = [np.vstack([_stack(N1.weights[0], N2.weights[0]), diff, -diff])]
    b = [np.concatenate([N1.biases[0], N2.biases[0], np.zeros(2 * n)])]
    carry = np.ones((1, 2 * n))  # |x1 - x2|_1, the sum of the 2n difference nodes
    for k in range(1, depth):
        W.append(_stack(_stack(N1.weights[k], N2.weights[k]), carry))
        b.append(np.concatenate([N1.biases[k], N2.biases[k], [0.0]]))
        carry = np.ones((1, 1))
    W_out = _stack(N1.weights[-1], N2.weights[-1])
    b_out = np.concatenate([N1.biases[-1], N2.biases[-1]])
    if relu_outputs:
        W.append(_stack(W_out, carry))
        b.append(np.append(b_out, 0.0))
        W_out, b_out, carry = np.eye(2 * m), np.zeros(2 * m), np.ones((1, 1))
    diff = np.hstack([np.eye(m), -np.eye(m)])
    diff = np.vstack([diff, -diff])
    W.append(_stack(diff @ W_out, carry))
    b.append(np.append(diff @ b_out, 0.0))
    # outputs: delta is the last node, gamma the sum of the 2m difference nodes
    W.append(np.vstack([np.append(np.zeros(2 * m), 1.0), np.append(np.ones(2 * m), 0.0)]))
    b.append(np.zeros(2))
    return NeuralNetwork(W, b)


# --------------------------------------------------------------- from controllers to runs


def _plant(A, B):
    A, B = np.atleast_2d(np.asarray(A, float)), np.asarray(B, float)
    B = B.reshape(-1, 1) if B.ndim < 2 else B
    if A.shape[0] != A.shape[1] or B.shape[0] != A.shape[0]:
        raise ValueError(f"A {A.shape} and B {B.shape} do not fit")
    return A, B


def _norm1(M):
    return float(np.abs(M).sum(axis=0).max())


def deviation_bound(A, B, L: float, eps: float, steps: int, *, start: float = 0.0) -> np.ndarray:
    """:math:`\\Delta_0, \\dots, \\Delta_{steps}` with :math:`\\|x_1(k) - x_2(k)\\|_1 \\le
    \\Delta_k` for runs of :math:`x^+ = A x + B u` under two :math:`(L, \\varepsilon)`-conformant
    controllers ([habeeb2024approximate], Thm. 1).

    :math:`\\Delta_{k+1} = h \\Delta_k + \\|B\\| \\varepsilon`, :math:`h = \\|A\\| + \\|B\\| L`.
    ``start`` is :math:`\\Delta_0`, the largest distance of the start states: 0 in the source; the
    recursion of its proof covers other values too [elementary]. The same bound holds with one
    disturbance added to both runs. Values too large for a float are ``inf``.

    :math:`\\Delta_k` is proven only while both runs were, up to step :math:`k - 1`, in the set on
    which the controllers are conformant. This function does not check it;
    :func:`compare_closed_loops` does."""
    A, B = _plant(A, B)
    if not (L >= 0 and eps >= 0 and start >= 0 and int(steps) >= 0):
        raise ValueError("L, eps, start and steps must be >= 0")
    h, c = _norm1(A) + _norm1(B) * float(L), _norm1(B) * float(eps)
    out = np.empty(int(steps) + 1)
    out[0] = start
    with np.errstate(over="ignore"):
        for k in range(int(steps)):
            # 0 * inf cannot occur: h = 0 keeps every value finite
            out[k + 1] = h * out[k] + c
    return out


@dataclass(frozen=True, eq=False)
class BestBound:
    """Several conformance results used together (:func:`best_bound`): ``delta[k]`` is the smallest
    of their bounds at step ``k``, attained by ``gaps[choice[k]]``."""

    gaps: tuple
    delta: np.ndarray
    choice: np.ndarray
    start: float

    @property
    def L(self) -> np.ndarray:
        """The L whose bound is the smallest, per step."""
        return np.array([g.L for g in self.gaps])[self.choice]


def _best(A, B, gaps, steps, start):
    D = np.stack([deviation_bound(A, B, g.L, g.upper, steps, start=start) for g in gaps])
    choice = D.argmin(axis=0)
    return BestBound(tuple(gaps), D[choice, np.arange(D.shape[1])], choice, float(start))


def _steepness(N, lo, hi, points=2000):
    """Largest slope of N in the one-norm between nearby sampled points (a guide, not a bound)."""
    rng = np.random.default_rng(0)
    x = rng.uniform(lo, hi, (points, lo.size))
    best = 0.0
    for a in range(lo.size):
        d = 1e-3 * (hi[a] - lo[a])
        if d > 0:
            y = x.copy()
            y[:, a] = np.where(x[:, a] + d <= hi[a], x[:, a] + d, x[:, a] - d)
            best = max(best, float(np.abs(N(y) - N(x)).sum(axis=1).max()) / d)
    return best


def best_bound(
    A, B, N1, N2, domain, steps: int, *, L=None, start: float = 0.0, **options
) -> BestBound:
    """The smallest deviation bound per step over several values of ``L``.

    Every ``L`` with its :math:`\\varepsilon^*(L)` gives a valid bound (Thm. 1 of
    [habeeb2024approximate]), so the smallest one is valid too. Which ``L`` is best depends on the
    plant and on the number of steps (R-0223, item 3). ``L`` None: 0 and nine multiples of the
    slope of the flatter controller (seen on samples), from 1/100 to 1.2 times; where they lie
    affects only how good the bound is. ``options`` go to :func:`conformance_gaps`."""
    _check_pair(N1, N2)
    domain, lo, hi = _domain(domain, N1.n_in)
    if L is None:
        s = min(_steepness(N1, lo, hi), _steepness(N2, lo, hi))
        L = s * np.array([0, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]) if s > 0 else [0.0]
    gaps = conformance_gaps(N1, N2, np.unique(L), domain, **options)
    return _best(A, B, gaps, steps, start)


@dataclass(frozen=True, eq=False)
class LoopComparison:
    """Two closed loops with one plant (:func:`compare_closed_loops`).

    ``delta[k]``: bound of :math:`\\|x_1(k) - x_2(k)\\|_1`, proven for :math:`k \\le` ``valid``
    and ``nan`` after. ``lo, hi`` (cells, k, n): boxes around the runs of the first loop, one row
    of boxes per cell of the start set, up to step ``valid``. ``reason``: why the bound stops."""

    A: np.ndarray
    B: np.ndarray
    N1: NeuralNetwork
    N2: NeuralNetwork
    X0: Box
    domain: Box
    bound: BestBound
    delta: np.ndarray
    valid: int
    lo: np.ndarray = field(repr=False)
    hi: np.ndarray = field(repr=False)
    reason: str = ""

    @property
    def steps(self) -> int:
        """Number of steps asked for."""
        return len(self.delta) - 1

    def second_loop(self) -> tuple:
        """Boxes ``(lo, hi)`` (cells, k, n) around the runs of the *second* loop, for steps up to
        ``valid``: those of the first loop, larger by ``delta[k]`` on every side. A set that they
        avoid is avoided by both loops, the use proposed in Sec. VIII of the source."""
        d = self.delta[: self.valid + 1][None, :, None]
        return self.lo - d, self.hi + d

    def simulate(self, x0) -> tuple:
        """Both runs from ``x0`` for all steps, each (steps + 1, n)."""
        out = []
        for N in (self.N1, self.N2):
            x = np.empty((self.steps + 1, self.A.shape[0]))
            x[0] = x0
            for k in range(self.steps):
                x[k + 1] = self.A @ x[k] + self.B @ N(x[k][None])[0]
            out.append(x)
        return tuple(out)

    def as_abstraction(self):
        """:func:`as_abstraction` of this comparison."""
        return as_abstraction(self)


def _split(X0, cells):
    lo, hi = np.asarray(X0.lo, float).reshape(-1), np.asarray(X0.hi, float).reshape(-1)
    cells = np.broadcast_to(np.asarray(cells, int), lo.shape)
    if np.any(cells < 1):
        raise ValueError("cells must be >= 1")
    cells = np.where(hi > lo, cells, 1)
    edges = [np.linspace(a, b, c + 1) for a, b, c in zip(lo, hi, cells)]
    low = np.stack(np.meshgrid(*[e[:-1] for e in edges], indexing="ij"), -1)
    top = np.stack(np.meshgrid(*[e[1:] for e in edges], indexing="ij"), -1)
    return low.reshape(-1, lo.size), top.reshape(-1, lo.size)


def _advance(A, B, N, lo, hi):
    """Boxes around the successors of boxes: the loop is affine in x plus B N(x), and N lies
    between affine functions of x."""
    c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
    if not np.any(r):
        x = c @ A.T + N(c) @ B.T
        return x, x
    f = N.linear_bounds(lo, hi)
    P, Q = np.maximum(B, 0.0), np.minimum(B, 0.0)
    slope = r[:, None, :] * A
    a_hi, a_lo = slope + P @ f.A_hi + Q @ f.A_lo, slope + P @ f.A_lo + Q @ f.A_hi
    b_hi = c @ A.T + f.b_hi @ P.T + f.b_lo @ Q.T
    b_lo = c @ A.T + f.b_lo @ P.T + f.b_hi @ Q.T
    lo, hi = b_lo - np.abs(a_lo).sum(-1), b_hi + np.abs(a_hi).sum(-1)
    return np.minimum(lo, hi), np.maximum(lo, hi)  # boxes of rounding size may come out crossed


def compare_closed_loops(
    A, B, N1, N2, X0, domain, steps: int, *, gaps=None, L=None, cells=1, start=0.0, **options
) -> LoopComparison:
    """How far apart are the runs of :math:`x^+ = A x + B N_1(x)` and
    :math:`x^+ = A x + B N_2(x)`?

    Theorem 1 of [habeeb2024approximate] (:func:`deviation_bound`) with its missing condition
    checked: while the bound is used, both runs must be in ``domain``, where conformance was
    computed. It is enough to follow the first loop: if :math:`x_1(j)` stays at least
    :math:`\\Delta_j` inside ``domain`` along every axis for :math:`j < k`, then :math:`x_2(j)` is
    in it too, and :math:`\\Delta_k` is proven (R-0222, item 2).

    Parameters
    ----------
    A, B : the plant.
    N1, N2 : the controllers; ``N1`` is the one whose runs are followed.
    X0 : start states, a point or a :class:`~ddma.core.Box`; both runs start in the same state, or
        at most ``start`` apart (one-norm), the first one in ``X0``.
    domain : the box on which the controllers are compared.
    steps : how many steps.
    gaps : results of :func:`conformance_gap` for these controllers on ``domain``, one or several;
        None: :func:`best_bound` computes them for the values ``L`` with ``options``.
    cells : split ``X0`` into this many boxes per axis; more give tighter boxes around the runs.
    """
    A, B = _plant(A, B)
    _check_pair(N1, N2)
    n = A.shape[0]
    if (N1.n_in, N1.n_out) != (n, B.shape[1]):
        raise ValueError("the controllers must map the plant's state to its input")
    domain, d_lo, d_hi = _domain(domain, n)
    if not isinstance(X0, Box):
        x = np.asarray(X0, float).reshape(-1)
        X0 = Box(x, x)
    _domain(X0, n)
    steps = int(steps)
    if gaps is None:
        bound = best_bound(A, B, N1, N2, domain, steps, L=L, start=start, **options)
    else:
        gaps = (gaps,) if isinstance(gaps, ConformanceGap) else tuple(gaps)
        if L is not None or options:
            raise ValueError("give either gaps, or L and options")
        for g in gaps:
            if np.any(np.asarray(g.domain.lo) > d_lo) or np.any(np.asarray(g.domain.hi) < d_hi):
                raise ValueError("a gap was computed on a set that does not contain the domain")
        bound = _best(A, B, gaps, steps, start)
    delta = bound.delta.copy()
    lo, hi = _split(X0, cells)
    los, his = [lo], [hi]
    valid, reason = steps, ""
    for k in range(steps):
        d = delta[k]
        out = (lo - d < d_lo) | (hi + d > d_hi)
        if np.any(out):
            valid = k
            ax = int(np.flatnonzero(out.any(axis=0))[0])
            reason = (
                f"from step {k} on a run may be outside the domain (coordinate {ax}: first loop in "
                f"[{lo[:, ax].min():.6g}, {hi[:, ax].max():.6g}], second at most {d:.6g} away)"
            )
            break
        lo, hi = _advance(A, B, N1, lo, hi)
        los.append(lo)
        his.append(hi)
    delta[valid + 1 :] = np.nan
    return LoopComparison(
        A, B, N1, N2, X0, domain, bound, delta, valid, np.stack(los, 1), np.stack(his, 1), reason
    )


def as_abstraction(result: LoopComparison):
    """The comparison as a :class:`~ddma.core.Abstraction`: loop 1 (concrete) and loop 2
    (abstract), related by an approximate bisimulation whose precision grows with the step.

    Both loops carry a step counter up to ``result.valid`` (:func:`ddma.core.with_step_counter`).
    The relation holds the pairs of states that the loops reach together from one start state; the
    distance is the one-norm and the precision at step k is ``result.delta[k]`` (R-0222, item 3).
    Only for loops that start in the same state."""
    from ..core import (
        Assumption,
        AtStep,
        Citation,
        DiscreteTimeSystem,
        Distance,
        Guarantee,
        Method,
        PerStep,
        Precision,
        Relation,
        RelationHolds,
        SameInput,
        with_step_counter,
    )
    from ..core.guarantee.abstractions import Abstraction

    if result.bound.start != 0:
        raise ValueError("the relation needs loops that start in the same state")
    A, B, n = result.A, result.B, result.A.shape[0]

    def loop(N, name):
        return DiscreteTimeSystem(
            dynamics=lambda x, u, w: x @ A.T + N(x) @ B.T,
            state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
            input_space=Box(np.zeros(1), np.zeros(1)),  # one input without effect
            initial=result.X0,
            name=name,
        )

    N = result.valid
    relation = Relation(
        "simulation",
        left="concrete",
        output_match=AtStep(Distance("1")),
        precision=Precision(PerStep(tuple(float(d) for d in result.delta[: N + 1]))),
        witness=None,
        interface=SameInput(),
        two_sided=True,
    )
    guarantee = Guarantee(
        RelationHolds(relation),
        assumptions=(
            Assumption(
                "floating_point",
                "bounds of the networks, of the runs and of the sums computed in floating point; "
                "rounding errors are not bounded",
                certified=False,
            ),
        ),
        sources=(Citation(SOURCE, "Def. 2, Thm. 1"),),
        results=("R-0222", "R-0223"),
        note="both loops stay in the domain of the comparison up to the step before the last one "
        "(R-0222, item 2) => pairs reached from one start state are within the bound",
    )
    method = Method(
        "ddma.methods.controller_conformance",
        parameters={
            "L": [g.L for g in result.bound.gaps],
            "eps": [g.upper for g in result.bound.gaps],
            "domain_lo": result.domain.lo,
            "domain_hi": result.domain.hi,
            "steps": N,
        },
    )
    return Abstraction(
        with_step_counter(loop(result.N1, "loop with controller 1"), N),
        with_step_counter(loop(result.N2, "loop with controller 2"), N),
        relation,
        (guarantee,),
        method,
    )
