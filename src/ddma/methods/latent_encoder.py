"""Encoders for latent-space abstractions: convex networks with skip layers, bounds, training.

An encoder :math:`h : \\mathbb{R}^{n_x} \\to \\mathbb{R}^{n_p}` maps a state to a point with
fewer coordinates (the *latent* point). `reed2025verification` (Sec. 4.1) takes an input-convex
network (Amos et al. 2017): with the activation :math:`\\varphi(t) = \\log(1 + e^t)`,

.. math:: y_1 = \\varphi(S_1 x + b_1), \\quad y_{k+1} = \\varphi(W_k y_k + S_{k+1} x + b_{k+1}),
          \\quad h(x) = W y_L + S x + b, \\quad W_k, W \\ge 0,

so every output is a convex function of :math:`x`. :class:`SkipNetwork` is this map, with or
without the sign condition.

**Bounds.** What a latent abstraction needs is a box that contains :math:`h` on a set.
:meth:`SkipNetwork.affine_image` gives one for the image of a box under an affine map plus an
error (which is what a Taylor model of the dynamics returns), from the mean value theorem with
an interval enclosure of the Jacobian and, for a convex network, from the tangent plane at the
centre, which lies below :math:`h` [elementary]. These bounds hold for sure. The source maps sets
by sampling and adds a radius that is printed too small (``R-0120``, item 6), so ddma does
not use it.

**Training.** :func:`fit_encoder` minimises the loss of the source (Sec. 4.2, terms :math:`L_1` to
:math:`L_5`) in NumPy, with two optional terms of ddma: *goal separation* and *progress*. The
source's own loss gives latent spaces in which no latent point stands for goal states only
(``R-0120``, item 5); the extra terms ask one convex output to be small on the goal set, large off
it, and to decrease along the dynamics until the goal is reached. Training needs no guarantee:
every claim is made about the finished network.

Rounding: floating point, not outward rounded; a relative margin of 1e-12 is added (a heuristic,
not a proof).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

__all__ = ["LOSS_WEIGHTS", "EncoderFit", "SkipNetwork", "fit_encoder", "random_skip_network"]

_MARGIN = 1e-12

#: the weights :math:`\\alpha_1, \\dots, \\alpha_5` of `reed2025verification`, App. B.7
LOSS_WEIGHTS = (1.0, 0.7, 0.5, 0.5, 0.8)


def _softplus(t):
    return np.logaddexp(0.0, t)


def _sigmoid(t):
    return 0.5 + 0.5 * np.tanh(0.5 * t)


def _times(lo, hi, M):
    """The interval matrix product ``[lo, hi] @ M``."""
    P, Q = np.maximum(M, 0.0), np.minimum(M, 0.0)
    return lo @ P + hi @ Q, hi @ P + lo @ Q


class SkipNetwork:
    """A softplus network whose hidden layers may read the input again (module docstring).

    Parameters
    ----------
    W : list of the L matrices on the previous hidden layer: :math:`W_1, \\dots, W_{L-1}` and the
        output's :math:`W`.
    S : list of the L + 1 matrices on the input :math:`x`, one per hidden layer and the output's;
        ``None`` where a layer has no skip (never for the first).
    b : list of the L + 1 bias vectors.
    convex : claim that every output is convex; refused when an entry of ``W`` is negative.
    """

    def __init__(self, W, S, b, *, convex: bool = True):
        self.W = [np.atleast_2d(np.asarray(M, float)) for M in W]
        self.S = [None if M is None else np.atleast_2d(np.asarray(M, float)) for M in S]
        self.b = [np.asarray(v, float).reshape(-1) for v in b]
        if not self.W or len(self.S) != len(self.W) + 1 or len(self.b) != len(self.S):
            raise ValueError("give L matrices W and L + 1 matrices S and vectors b, L >= 1")
        if self.S[0] is None:
            raise ValueError("the first layer must read the input")
        n = self.S[0].shape[1]
        for k, (M, v) in enumerate(zip(self.S, self.b)):
            if M is not None and M.shape != (v.size, n):
                raise ValueError(f"S[{k}] has shape {M.shape}, expected {(v.size, n)}")
            if k and self.W[k - 1].shape != (v.size, self.b[k - 1].size):
                raise ValueError(f"W[{k - 1}] has shape {self.W[k - 1].shape}")
        if not all(np.all(np.isfinite(p)) for p in self.parameters()):
            raise ValueError("the weights must be finite")
        self.convex = bool(convex)
        if self.convex and any(np.any(M < 0) for M in self.W):
            raise ValueError("a convex network needs W >= 0")

    def parameters(self) -> list:
        """The weight arrays (not copies), in the order of :meth:`backward`'s gradients."""
        return [*self.W, *(M for M in self.S if M is not None), *self.b]

    @property
    def n_in(self) -> int:
        """Number of inputs."""
        return self.S[0].shape[1]

    @property
    def n_out(self) -> int:
        """Number of outputs."""
        return self.b[-1].size

    # ------------------------------------------------------------------------ values
    def forward(self, x) -> tuple:
        """``(h(x), tape)`` for rows ``x``; the tape is what :meth:`backward` reads."""
        x = np.asarray(x, float)
        a = x @ self.S[0].T + self.b[0]
        pre, y = [a], [_softplus(a)]
        for M, S, b in zip(self.W, self.S[1:], self.b[1:]):
            a = y[-1] @ M.T + b
            if S is not None:
                a = a + x @ S.T
            pre.append(a)
            y.append(_softplus(a))
        return pre[-1], (x, pre, y)

    def __call__(self, x) -> np.ndarray:
        """:math:`h(x)` for rows ``x`` (k, n_in)."""
        return self.forward(x)[0]

    def backward(self, tape, G) -> tuple:
        """``(gradients, d loss / d x)`` from ``G`` = d loss / d output, one row per point; the
        gradients are summed over the rows, in the order of :meth:`parameters`."""
        x, pre, y = tape
        gW, gS, gb = [None] * len(self.W), [None] * len(self.S), [None] * len(self.b)
        gx = np.zeros_like(x)
        for k in range(len(self.W), -1, -1):
            if k < len(self.W):
                G = G * _sigmoid(pre[k])
            gb[k] = G.sum(axis=0)
            if self.S[k] is not None:
                gS[k] = G.T @ x
                gx += G @ self.S[k]
            if k:
                gW[k - 1] = G.T @ y[k - 1]
                G = G @ self.W[k - 1]
        return [*gW, *(g for g in gS if g is not None), *gb], gx

    def jacobian(self, x) -> np.ndarray:
        """The Jacobian (k, n_out, n_in) at the rows ``x``."""
        _, (_, pre, _) = self.forward(x)
        k = len(pre[0])
        J = np.broadcast_to(self.W[-1], (k, *self.W[-1].shape))
        out = np.zeros((k, self.n_out, self.n_in))
        if self.S[-1] is not None:
            out += self.S[-1]
        for i in range(len(self.W) - 1, -1, -1):
            J = J * _sigmoid(pre[i])[:, None, :]
            if self.S[i] is not None:
                out += J @ self.S[i]
            if i:
                J = J @ self.W[i - 1]
        return out

    # ------------------------------------------------------------------------ bounds
    def jacobian_bounds(self, lo, hi) -> tuple:
        """``(J_lo, J_hi)`` (k, n_out, n_in): entrywise bounds of the Jacobian on the boxes
        ``[lo, hi]`` (rows), by interval arithmetic [elementary]."""
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        rates = []
        yl = yh = None
        for k in range(len(self.W)):
            if self.S[k] is not None:
                al, ah = _times(lo, hi, self.S[k].T)
            else:
                al = ah = 0.0
            if k:
                cl, ch = _times(yl, yh, self.W[k - 1].T)
                al, ah = al + cl, ah + ch
            al, ah = al + self.b[k], ah + self.b[k]
            rates.append((_sigmoid(al), _sigmoid(ah)))
            yl, yh = _softplus(al), _softplus(ah)
        shape = (len(lo), self.n_out, self.n_in)
        Jl, Jh = np.zeros(shape), np.zeros(shape)
        if self.S[-1] is not None:
            Jl, Jh = Jl + self.S[-1], Jh + self.S[-1]
        Dl = Dh = np.broadcast_to(self.W[-1], (len(lo), *self.W[-1].shape))
        for k in range(len(self.W) - 1, -1, -1):
            rl, rh = rates[k][0][:, None, :], rates[k][1][:, None, :]
            # the rates are positive
            Dl, Dh = np.where(Dl >= 0, Dl * rl, Dl * rh), np.where(Dh >= 0, Dh * rh, Dh * rl)
            if self.S[k] is not None:
                a, b = _times(Dl, Dh, self.S[k])
                Jl, Jh = Jl + a, Jh + b
            if k:
                Dl, Dh = _times(Dl, Dh, self.W[k - 1])
        return Jl, Jh

    def affine_image(self, center, linear=None, error=None) -> tuple:
        """``(lo, hi)`` (k, n_out) containing :math:`h(c + A t + e)` for all
        :math:`t \\in [-1, 1]^d` and :math:`|e| \\le r`: ``center`` c (k, n_in), ``linear`` A
        (k, n_in, d) or None, ``error`` r (k, n_in) or None.

        With :math:`w = |A| 1 + r` and Jacobian bounds of middle M and half width R on
        :math:`c \\pm w`: :math:`|h - h(c)| \\le |M A| 1 + |M| r + R w` (mean value theorem).
        For a convex network also :math:`h \\ge h(c) - |\\nabla h(c) A| 1 - |\\nabla h(c)| r`
        (the tangent plane). [elementary]"""
        c = np.atleast_2d(np.asarray(center, float))
        A = np.zeros((*c.shape, 0)) if linear is None else np.asarray(linear, float)
        r = np.zeros_like(c) if error is None else np.asarray(error, float)
        if np.any(r < 0) or not np.all(np.isfinite(r)):
            raise ValueError("the error must be finite and nonnegative")
        w = np.abs(A).sum(axis=-1) + r
        # the box is widened a little, so that rounding of c +- w cannot cut it
        pad = _MARGIN * (1 + np.abs(c) + w)
        Jl, Jh = self.jacobian_bounds(c - w - pad, c + w + pad)
        v = self(c)

        def spread(J):
            return np.abs(J @ A).sum(axis=-1) + np.einsum("kij,kj->ki", np.abs(J), r)

        s = spread(0.5 * (Jl + Jh)) + np.einsum("kij,kj->ki", 0.5 * (Jh - Jl), w)
        lo, hi = v - s, v + s
        if self.convex:
            lo = np.maximum(lo, v - spread(self.jacobian(c)))
        m = _MARGIN * (1 + np.abs(v) + s)
        return lo - m, hi + m

    def box_bounds(self, z_lo, z_hi) -> tuple:
        """``(lo, hi)`` (k, n_out) containing the values on each box (the contract
        :class:`ddma.core.IntervalMap`)."""
        lo, hi = np.atleast_2d(np.asarray(z_lo, float)), np.atleast_2d(np.asarray(z_hi, float))
        r = 0.5 * (hi - lo)
        return self.affine_image(0.5 * (lo + hi), r[:, :, None] * np.eye(self.n_in))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "skip_network",
            "W": [M.tolist() for M in self.W],
            "S": [None if M is None else M.tolist() for M in self.S],
            "b": [v.tolist() for v in self.b],
            "convex": self.convex,
        }

    @classmethod
    def from_dict(cls, d) -> SkipNetwork:
        """The network of :meth:`to_dict`."""
        return cls(d["W"], d["S"], d["b"], convex=d["convex"])

    def __repr__(self) -> str:
        sizes = " x ".join(map(str, (self.n_in, *(v.size for v in self.b))))
        return f"SkipNetwork({sizes}, {'convex' if self.convex else 'not convex'})"


def random_skip_network(sizes, rng, *, convex: bool = True, skips=None) -> SkipNetwork:
    """Random weights for ``sizes = (inputs, hidden..., outputs)``, uniform with bound
    1 / sqrt(inputs of the layer); for a convex network the matrices W are the absolute values,
    divided by the square root of their width so that sums stay moderate. ``skips``: indices of
    the later layers that read the input again (1: second hidden layer, ..., the last index is
    the output layer; default all)."""
    sizes = [int(s) for s in sizes]
    if len(sizes) < 3 or min(sizes) < 1:
        raise ValueError("sizes must be (inputs, at least one hidden width, outputs)")
    n, L = sizes[0], len(sizes) - 2
    skips = set(range(1, L + 1)) if skips is None else {int(k) for k in skips}
    if not skips <= set(range(1, L + 1)):
        raise ValueError(f"skips must lie in 1..{L}")

    def draw(rows, cols):
        return rng.uniform(-1, 1, (rows, cols)) / np.sqrt(cols)

    W = [draw(b, a) for a, b in zip(sizes[1:-1], sizes[2:])]
    if convex:
        W = [np.abs(M) / np.sqrt(M.shape[1]) for M in W]
    S = [draw(sizes[k + 1], n) if k == 0 or k in skips else None for k in range(L + 1)]
    b = [rng.uniform(-1, 1, s) / np.sqrt(n) for s in sizes[1:]]
    return SkipNetwork(W, S, b, convex=convex)


class _Adam:
    """Adam for one list of arrays, changed in place."""

    def __init__(self, parameters):
        self.p = parameters
        self.m = [np.zeros_like(p) for p in parameters]
        self.v = [np.zeros_like(p) for p in parameters]
        self.t = 0

    def step(self, grads, rate):
        self.t += 1
        c1, c2 = 1 - 0.9**self.t, 1 - 0.999**self.t
        for p, m, v, g in zip(self.p, self.m, self.v, grads):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= rate / c1 * m / (np.sqrt(v / c2) + 1e-8)


@dataclass(frozen=True, eq=False)
class EncoderFit:
    """What :func:`fit_encoder` returns: the ``encoder``; the other two networks of the training,
    which carry no guarantee, ``dynamics`` (latent point to the centre and, before softplus, the
    radius of a ball) and ``decoder``; and the mean of every loss term over the last tenth of the
    iterations (``losses``)."""

    encoder: SkipNetwork
    dynamics: SkipNetwork
    decoder: SkipNetwork
    losses: dict = field(default_factory=dict)


def _unit(D, axis=1):
    """``(|D|, D / |D|)`` per row, with 0 for a zero row."""
    r = np.sqrt((D * D).sum(axis=axis))
    return r, D / np.maximum(r, 1e-12)[:, None]


def fit_encoder(
    step: Callable,
    draw: Callable,
    n_latent: int,
    hidden=(32, 32),
    *,
    rng,
    weights=LOSS_WEIGHTS,
    keep=(),
    goal: Callable | None = None,
    goal_output: int = -1,
    goal_weight: float = 20.0,
    goal_margin: float = 0.1,
    progress_weight: float = 0.0,
    progress_margin: float = 0.1,
    skips=None,
    iterations: int = 4000,
    batch: int = 256,
    rate: float = 3e-3,
    final_rate: float = 1e-5,
    pair_scale=None,
) -> EncoderFit:
    """Train an encoder with the loss of `reed2025verification`, Sec. 4.2.

    With the encoder h, a ball of centre :math:`\\hat g_c(z)` and radius :math:`\\hat g_r(z)`,
    and a decoder :math:`h_d`, the loss is the mean over a batch of
    :math:`\\sum_j \\alpha_j L_j`:

    - :math:`L_1 = \\max\\{0, |h(f(x)) - \\hat g_c(h(x))| - \\hat g_r(h(x))\\}`,
      :math:`L_2 = \\hat g_r(h(x))`, :math:`L_3 = |x - h_d(h(x))|`;
    - :math:`L_4 = \\mathbb{E}[\\tfrac12 |x - h_d(z)|^2] + KL(q(z | x), N(0, I))` for
      :math:`q(z | x) = N(h(x), \\operatorname{diag}(s^2))`. The source prints neither the variance
      nor the output law: one trained variance per latent coordinate and unit output variance are
      ddma's choice;
    - :math:`L_5 = \\big| |x - x'| - |h(x) - h(x')| \\big|` for pairs of the batch
      (``pair_scale``: weights of the state coordinates in the first norm).

    ``goal`` (ddma's term, not in the source): ``goal(x)`` gives rows of True for goal states.
    ``goal_weight`` times the mean of :math:`\\max(0, m \\pm h_i(x))` is added, + on the goal set
    and - off it, for the output i = ``goal_output`` and m = ``goal_margin``: the set
    :math:`\\{h_i \\le 0\\}` then approaches the goal set, which must be nearly convex for this
    to work. Goal and other states get equal weight. ``progress_weight`` (ddma's, too) times the
    mean of :math:`\\max(0, h_i(f(x)) - h_i(x) + m')` over the states off the goal set is added,
    :math:`m'` = ``progress_margin``: the latent coordinate that decides about the goal then
    decreases along runs.

    Parameters
    ----------
    step : :math:`f`, rows to rows. Only its values at the drawn states are used.
    draw : ``draw(rng, k)`` gives ``k`` training states as rows (for a data set, rows of it).
    n_latent : :math:`n_p`. ``hidden``: widths of the encoder; the other two networks use the same.
    keep : indices of states copied to the first latent coordinates, as the source does with
        :math:`x_1` in its first example.
    skips : see :func:`random_skip_network`.
    """
    a1, a2, a3, a4, a5 = map(float, weights)
    x = np.asarray(draw(rng, 2), float)
    n, p, keep = x.shape[1], int(n_latent), [int(i) for i in keep]
    if not 1 <= p or len(keep) > p:
        raise ValueError("n_latent must be positive and at least the number of kept states")
    scale = np.ones(n) if pair_scale is None else np.asarray(pair_scale, float)
    h = random_skip_network((n, *hidden, p), rng, skips=skips)
    g = random_skip_network((p, *hidden, p + 1), rng, convex=False)
    d = random_skip_network((p, *hidden, n), rng, convex=False)
    if keep and h.S[-1] is None:
        raise ValueError("kept states need a skip to the output layer")

    def project():
        for M in h.W:
            np.maximum(M, 0.0, out=M)
        for row, i in enumerate(keep):
            h.W[-1][row], h.S[-1][row], h.b[-1][row] = 0.0, np.eye(n)[i], 0.0

    project()
    s_log = np.full(p, -2.0)  # log of the latent standard deviations
    adam = [_Adam(net.parameters()) for net in (h, g, d)] + [_Adam([s_log])]
    names = ("inclusion", "radius", "decoding", "variational", "distance", "goal", "progress")
    tail, total = max(1, int(iterations) // 10), np.zeros(7)
    for it in range(int(iterations)):
        x = np.asarray(draw(rng, int(batch)), float)
        k = len(x)
        z, tz = h.forward(x)
        zn, tn = h.forward(np.asarray(step(x), float))
        Gz, Gn = np.zeros_like(z), np.zeros_like(zn)
        out, tg = g.forward(z)
        radius = _softplus(out[:, p])
        e, ue = _unit(zn - out[:, :p])
        on = (e > radius).astype(float)
        dc = a1 * on[:, None] * ue / k
        dr = (a2 - a1 * on) / k * _sigmoid(out[:, p])
        gg, gz = g.backward(tg, np.column_stack([-dc, dr]))
        Gn += dc
        Gz += gz
        y, td = d.forward(z)
        e3, u3 = _unit(y - x)
        gd, gz = d.backward(td, a3 * u3 / k)
        Gz += gz
        noise = rng.standard_normal(z.shape)
        sd = np.exp(s_log)
        y, td = d.forward(z + sd * noise)
        gd4, gz = d.backward(td, a4 * (y - x) / k)
        Gz += gz + a4 * z / k
        gs = (gz * noise).sum(axis=0) * sd + a4 * (sd**2 - 1.0)
        L4 = 0.5 * ((y - x) ** 2).sum(1).mean() + 0.5 * (
            (z * z).sum(1).mean() + np.sum(sd**2 - 1 - 2 * s_log)
        )
        other = np.roll(np.arange(k), 1)
        far, uz = _unit(z - z[other])
        gap = _unit((x - x[other]) * scale)[0] - far
        dz = -a5 * np.sign(gap)[:, None] * uz / k
        Gz += dz
        np.subtract.at(Gz, other, dz)
        L6 = L7 = 0.0
        if goal is not None:
            inside = np.asarray(goal(x), bool).reshape(-1)
            sign = np.where(inside, 1.0, -1.0)
            share = np.where(inside, 0.5 / max(1, inside.sum()), 0.5 / max(1, (~inside).sum()))
            hinge = goal_margin + sign * z[:, goal_output]
            Gz[:, goal_output] += goal_weight * share * sign * (hinge > 0)
            L6 = float(np.sum(share * np.maximum(hinge, 0.0)))
            if progress_weight:
                rise = zn[:, goal_output] - z[:, goal_output] + progress_margin
                late = progress_weight * (~inside & (rise > 0)) / max(1, (~inside).sum())
                Gn[:, goal_output] += late
                Gz[:, goal_output] -= late
                L7 = float(np.maximum(rise, 0.0)[~inside].mean()) if (~inside).any() else 0.0
        gh = [a + b for a, b in zip(h.backward(tz, Gz)[0], h.backward(tn, Gn)[0])]
        eta = final_rate + (rate - final_rate) * 0.5 * (1 + np.cos(np.pi * it / iterations))
        for opt, grad in zip(adam, (gh, gg, [a + b for a, b in zip(gd, gd4)], [gs])):
            norm = np.sqrt(sum(float((v * v).sum()) for v in grad))
            opt.step([v * min(1.0, 10.0 / (norm + 1e-12)) for v in grad], eta)
        project()
        if it >= iterations - tail:
            total += [np.maximum(e - radius, 0).mean(), radius.mean(), e3.mean(), L4,
                      np.abs(gap).mean(), L6, L7]  # fmt: skip
    return EncoderFit(h, g, d, dict(zip(names, (total / tail).tolist())))
