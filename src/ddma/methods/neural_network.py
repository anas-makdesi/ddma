"""Feed-forward networks as maps: evaluation, certified bounds on boxes, training.

A :class:`NeuralNetwork` is
:math:`N(z) = W_L \\sigma(\\cdots \\sigma(W_1 z + b_1) \\cdots) + b_L`
with :math:`\\sigma(y) = \\max(y, \\alpha y)` (ReLU for :math:`\\alpha = 0`, leaky ReLU
for :math:`0 < \\alpha < 1`), the networks of [mathiesen2025certified], Sec. 2.1. It is an
ordinary NumPy function on rows, so it can be used wherever ddma takes a function, and it
offers the map-level model contract (:class:`ddma.core.IntervalMap`): ``box_bounds``.
:math:`\\sigma` can also be tanh or the logistic function :math:`1 / (1 + e^{-y})`
(``activation``), the other two activations of [adams2022formal], Sec. II.

Bounds. :meth:`NeuralNetwork.linear_bounds` is backward linear bound propagation (CROWN,
[zhang2018crown], Thm. 3.2 and Cor. 3.3; [mathiesen2025certified], App. D.2): on a box, each
neuron whose input can change sign is replaced by one line above and one below, and the
output bound is propagated back to the input, which gives affine functions below and above
the network on the box. The input ranges of the neurons are computed the same way, layer by
layer, and intersected with interval arithmetic. Many boxes are handled in one call.

Training. :func:`fit_network` minimises the source's loss, eq. (3), the mean squared error
plus :math:`\\lambda_{\\max}` times the largest error of the batch, with AdamW, a cosine step
size and gradient clipping (App. B), in NumPy only. Training needs no guarantee: the error
of the result is certified afterwards (:mod:`ddma.methods.neural_abstraction`).

Rounding: ordinary floating point, not outward rounded.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["LinearBounds", "NeuralNetwork", "fit_network"]

ACTIVATIONS = ("relu", "tanh", "sigmoid")


@dataclass(frozen=True, eq=False)
class LinearBounds:
    """Affine bounds of a map on boxes, in the normalised variables :math:`t \\in [-1, 1]^d`
    (:math:`z = c + \\delta \\odot t`, one box per row):
    ``b_lo + A_lo t <= g(z) <= b_hi + A_hi t``; ``A_*`` (k, m, d), ``b_*`` (k, m). The
    linear bounding functions of [mathiesen2025certified], Remark 1 and App. D."""

    A_lo: np.ndarray
    b_lo: np.ndarray
    A_hi: np.ndarray
    b_hi: np.ndarray

    def interval(self) -> tuple:
        """``(lo, hi)`` (k, m): the range of the bounds over the boxes."""
        return (
            self.b_lo - np.abs(self.A_lo).sum(axis=-1),
            self.b_hi + np.abs(self.A_hi).sum(axis=-1),
        )


def _boxes(lo, hi, d):
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    if lo.shape != hi.shape or lo.shape[1] != d:
        raise ValueError(f"boxes must be rows of {d} coordinates, got {lo.shape}, {hi.shape}")
    if np.any(lo > hi) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("boxes must be finite with lo <= hi")
    return lo, hi


def _s_lines(f, rate, lo, up):
    """A line above and a line below an increasing function ``f`` with derivative ``rate`` that is
    convex for y < 0 and concave for y > 0, on [lo, up]: ``(slope, constant)`` of each
    ([zhang2018crown], Tables 2 and 3, Sec. 3.3).

    On a side where ``f`` only bends one way: the chord and the tangent at the middle. Else the
    line above is the tangent at some d > 0 that passes above the left end (then it is above
    ``f`` on [0, up] by concavity, and on [lo, 0] by convexity, being above both ends), or the
    chord when no such d <= up exists. The line below is the mirror image."""
    f_lo, f_up = f(lo), f(up)
    width = up - lo
    flat = width < 1e-7  # a chord would be mostly rounding; f is increasing
    chord = np.where(flat, 0.0, (f_up - f_lo) / np.where(flat, 1.0, width))
    mid = 0.5 * (lo + up)

    def touching(end, f_end, far, sign):
        # bisection for the smallest |d| whose tangent is on the right side of (end, f_end);
        # `good` always is, wherever the search stops
        good, bad = far, np.zeros_like(far)
        for _ in range(30):
            d = 0.5 * (good + bad)
            ok = sign * (f(d) + rate(d) * (end - d) - f_end) >= 0
            good, bad = np.where(ok, d, good), np.where(ok, bad, d)
        return good, sign * (f(far) + rate(far) * (end - far) - f_end) >= 0

    d_up, tangent_up = touching(lo, f_lo, np.maximum(up, 0.0), 1.0)
    d_low, tangent_low = touching(up, f_up, np.minimum(lo, 0.0), -1.0)
    d_up, tangent_up = np.where(lo >= 0, mid, d_up), (lo >= 0) | ((up > 0) & tangent_up)
    d_low, tangent_low = np.where(up <= 0, mid, d_low), (up <= 0) | ((lo < 0) & tangent_low)
    s = np.where(tangent_up & ~flat, rate(d_up), chord)
    t = np.where(tangent_up & ~flat, f(d_up) - s * d_up, np.where(flat, f_up, f_lo - s * lo))
    low = np.where(tangent_low & ~flat, rate(d_low), chord)
    below = np.where(
        tangent_low & ~flat, f(d_low) - low * d_low, np.where(flat, f_lo, f_lo - low * lo)
    )
    return s, t, low, below


class NeuralNetwork:
    """A feed-forward network with ReLU, leaky ReLU, tanh or sigmoid hidden layers and a linear
    output.

    Parameters
    ----------
    weights, biases : per layer, ``W_k`` (n_k, n_{k-1}) and ``b_k`` (n_k,); the last pair is
        the output layer.
    slope : :math:`\\alpha \\in [0, 1)`, the slope of the activation for negative inputs
        (0: ReLU; PyTorch's leaky ReLU uses 0.01).
    activation : ``"relu"`` (with ``slope``), ``"tanh"`` or ``"sigmoid"``, for all hidden layers.
    """

    def __init__(
        self,
        weights: Sequence,
        biases: Sequence,
        *,
        slope: float = 0.0,
        activation: str = "relu",
    ):
        self.weights = [np.atleast_2d(np.asarray(W, float)) for W in weights]
        self.biases = [np.asarray(b, float).reshape(-1) for b in biases]
        self.slope = float(slope)
        if len(self.weights) != len(self.biases) or not self.weights:
            raise ValueError("give one weight matrix and one bias vector per layer")
        for k, (W, b) in enumerate(zip(self.weights, self.biases)):
            if W.shape[0] != b.size or (k and W.shape[1] != self.weights[k - 1].shape[0]):
                raise ValueError(f"layer {k}: shapes {W.shape} and {b.shape} do not fit")
            if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
                raise ValueError(f"layer {k} has weights that are not finite")
        if not 0.0 <= self.slope < 1.0:
            raise ValueError("slope must lie in [0, 1)")
        self.activation = str(activation)
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if self.activation != "relu" and self.slope:
            raise ValueError("slope is for relu only")

    @property
    def n_in(self) -> int:
        """Number of inputs."""
        return self.weights[0].shape[1]

    @property
    def n_out(self) -> int:
        """Number of outputs."""
        return self.weights[-1].shape[0]

    @property
    def hidden(self) -> tuple:
        """Widths of the hidden layers."""
        return tuple(b.size for b in self.biases[:-1])

    @property
    def n_parameters(self) -> int:
        """Number of weights and biases."""
        return sum(W.size + b.size for W, b in zip(self.weights, self.biases))

    def __call__(self, z):
        """:math:`N(z)` for rows ``z`` (k, n_in). Written with NumPy operations, so it also
        accepts :class:`ddma.numerics.interval.Interval` and Taylor-model arrays."""
        y = z
        last = len(self.weights) - 1
        for k, (W, b) in enumerate(zip(self.weights, self.biases)):
            y = y @ W.T + b
            if k < last:
                y = self._activate(y)
        return y

    def _activate(self, y):
        if self.activation == "relu":
            return np.maximum(y, self.slope * y if self.slope else 0.0)
        return np.tanh(y) if self.activation == "tanh" else 0.5 + 0.5 * np.tanh(0.5 * y)

    # ------------------------------------------------------------------------- bounds
    def _ranges(self, c, r, mode="backward"):
        """Input ranges ``(l, u)`` (k, n_j) of every hidden layer on the boxes: interval
        arithmetic intersected with affine bounds propagated forward through the layers
        (``"forward"``, cheap for few inputs) and, for ``"backward"``, with CROWN for the
        neurons that these leave undecided on some box."""
        relu = self.activation == "relu"
        k, d = c.shape
        out = []
        lo, hi = c - r, c + r
        AL = AU = r[:, None, :] * np.eye(d)  # affine bounds of the layer's input, in t
        bL = bU = c
        for j, (W, b) in enumerate(zip(self.weights[:-1], self.biases[:-1])):
            P, Q = np.maximum(W, 0.0), np.minimum(W, 0.0)
            nl, nu = lo @ P.T + hi @ Q.T + b, hi @ P.T + lo @ Q.T + b
            AL, AU = P @ AL + Q @ AU, P @ AU + Q @ AL
            bL, bU = bL @ P.T + bU @ Q.T + b, bU @ P.T + bL @ Q.T + b
            nl = np.maximum(nl, bL - np.abs(AL).sum(-1))
            nu = np.minimum(nu, bU + np.abs(AU).sum(-1))
            if j and mode == "backward":
                bent = (nl < 0) & (nu > 0) if relu else nl < nu
                free = np.flatnonzero(np.any(bent, axis=0))
                if free.size:
                    B = self._backward(np.eye(b.size)[free], j, out, c, r)
                    nl[:, free] = np.maximum(nl[:, free], B.b_lo - np.abs(B.A_lo).sum(-1))
                    nu[:, free] = np.minimum(nu[:, free], B.b_hi + np.abs(B.A_hi).sum(-1))
            nl = np.minimum(nl, nu)  # crossed by rounding only
            out.append((nl, nu))
            lo, hi = self._activate(nl), self._activate(nu)
            s, t, low, below = self._lines(nl, nu)
            # every line has a slope >= 0
            AL, bL = AL * low[..., None], bL * low + below
            AU, bU = AU * s[..., None], bU * s + t
        return out

    def _lines(self, lo, up):
        """The activation on [lo, up] (Tables 2-3 of [zhang2018crown]): the line above, slope
        ``s`` and constant ``t``, and the line below, slope ``low`` and constant ``below``. For
        ReLU that one goes through 0 (the slope of the larger side, their adaptive choice,
        Sec. 3.2). The tables are for ReLU and for tanh and sigmoid (:func:`_s_lines`); the lines
        for a leaky ReLU (two slopes a < 1) follow the same way [elementary]."""
        if self.activation != "relu":
            return _s_lines(self._activate, self._rate, lo, up)
        a = self.slope
        on, off = lo >= 0, up <= 0
        w = np.where(on | off, 1.0, up - lo)
        s = np.where(on, 1.0, np.where(off, a, (up - a * lo) / w))
        t = np.where(on | off, 0.0, up - s * up)
        low = np.where(on, 1.0, np.where(off, a, np.where(up >= -lo, 1.0, a)))
        return s, t, low, 0.0

    def _rate(self, y):
        """The derivative of tanh or of the sigmoid."""
        if self.activation == "tanh":
            return 1.0 - np.tanh(y) ** 2
        return 0.25 * (1.0 - np.tanh(0.5 * y) ** 2)

    def _backward(self, C, layer, ranges, c, r) -> LinearBounds:
        """Affine bounds of ``C`` times the pre-activation of ``layer``; ``C`` (p, n_out of
        the layer), or (k, p, n) with rows of its own for each box."""
        W, b = self.weights[layer], self.biases[layer]
        k, p = c.shape[0], C.shape[-2]
        A = np.broadcast_to(C @ W, (k, p, W.shape[1]))
        up, lo = A, A
        bu = np.broadcast_to(C @ b, (k, p)).copy()
        bl = bu.copy()
        for j in range(layer - 1, -1, -1):
            s, t, low, below = self._lines(*ranges[j])
            smooth = self.activation != "relu"  # else the line below has no constant
            W, b = self.weights[j], self.biases[j]
            pos, neg = np.maximum(up, 0.0), np.minimum(up, 0.0)
            bu += np.einsum("kpi,ki->kp", pos, t)
            if smooth:
                bu += np.einsum("kpi,ki->kp", neg, below)
            up = pos * s[:, None, :] + neg * low[:, None, :]
            bu += up @ b
            up = up @ W
            pos, neg = np.maximum(lo, 0.0), np.minimum(lo, 0.0)
            bl += np.einsum("kpi,ki->kp", neg, t)
            if smooth:
                bl += np.einsum("kpi,ki->kp", pos, below)
            lo = pos * low[:, None, :] + neg * s[:, None, :]
            bl += lo @ b
            lo = lo @ W
        bu += np.einsum("kpi,ki->kp", up, c)
        bl += np.einsum("kpi,ki->kp", lo, c)
        return LinearBounds(lo * r[:, None, :], bl, up * r[:, None, :], bu)

    def linear_bounds(self, lo, hi) -> LinearBounds:
        """Affine functions below and above the network on each box ``[lo, hi]`` (rows)
        ([zhang2018crown], Thm. 3.2)."""
        lo, hi = _boxes(lo, hi, self.n_in)
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        return self._backward(np.eye(self.n_out), len(self.weights) - 1, self._ranges(c, r), c, r)

    def lipschitz_bound(self) -> float:
        """A Lipschitz constant in the infinity norm: the largest row sum of
        :math:`|W_L| \\cdots |W_1|`. All activations here have slopes in [0, 1], so every
        generalised Jacobian is :math:`W_L D_{L-1} \\cdots D_1 W_1` with diagonal
        :math:`0 \\le D_k \\le I` and is bounded entrywise by that product [elementary]. Never
        larger than the product of the norms of the layers, the plain bound that
        [combettes2020lipschitz] improve on in their setting."""
        if self.activation not in ("relu", "tanh", "sigmoid"):
            raise ValueError(f"no Lipschitz bound for activation {self.activation!r}")
        S = np.ones(self.n_in)
        for W in self.weights:
            S = np.abs(W) @ S
        return float(S.max())

    def _output_bounds(self, outputs, c, r) -> LinearBounds:
        """Affine bounds of output ``outputs[i]`` alone on box ``i`` (one row per box)."""
        C = np.eye(self.n_out)[outputs][:, None, :]
        return self._backward(C, len(self.weights) - 1, self._ranges(c, r), c, r)

    def box_bounds(self, z_lo, z_hi) -> tuple:
        """``(lo, hi)`` (k, n_out) containing the network's values on each box (the
        contract :class:`ddma.core.IntervalMap`)."""
        return self.linear_bounds(z_lo, z_hi).interval()

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "neural_network",
            "weights": [W.tolist() for W in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "slope": self.slope,
            "activation": self.activation,
        }

    @classmethod
    def from_dict(cls, d) -> NeuralNetwork:
        """The network of :meth:`to_dict`."""
        return cls(
            d["weights"],
            d["biases"],
            slope=d.get("slope", 0.0),
            activation=d.get("activation", "relu"),
        )

    def __repr__(self) -> str:
        sizes = " x ".join(map(str, (self.n_in, *self.hidden, self.n_out)))
        kind = f"slope={self.slope:g}" if self.activation == "relu" else self.activation
        return f"NeuralNetwork({sizes}, {kind})"


def fit_network(
    f,
    lo,
    hi,
    hidden=(64, 64),
    *,
    rng,
    slope: float = 0.0,
    iterations: int = 5000,
    batch: int = 1024,
    rate: float = 1e-3,
    final_rate: float = 1e-6,
    weight_decay: float = 1e-4,
    max_weight: float = 1e-3,
    clip: float = 1.0,
    resample: int = 1,
    scale: bool | str = True,
    draw=None,
) -> NeuralNetwork:
    """Train a network on the function ``f`` (rows (k, d) to rows (k, m)) over the box
    ``[lo, hi]`` ([mathiesen2025certified], Sec. 2.1, eq. (3), and App. B).

    The loss is the mean squared error (mean over points and outputs, as in the authors'
    code) plus ``max_weight`` (:math:`\\lambda_{\\max}`) times the largest error of the
    batch, on ``batch`` points drawn uniformly from the box every ``resample`` iterations;
    AdamW with step ``rate`` going down to ``final_rate`` along a cosine, ``weight_decay``,
    and the gradient's norm clipped at ``clip``. The defaults are smaller than the source's
    (50,000 iterations of 4,096 points). ``rng``: a :class:`numpy.random.Generator`.

    ``scale`` (ddma's choice, not in the source): train in inputs scaled to
    :math:`[-1, 1]` and outputs scaled by their spread on a first batch, and fold the
    scaling into the first and last layer, so the result is a plain network. True scales
    each output by its own spread, so the errors are small relative to each output;
    ``"common"`` scales all outputs by the largest spread, which suits one error bound for
    all outputs, as in the source; False scales nothing. No guarantee is attached: certify
    the result.

    ``draw(rng, k) -> (Z, Y)`` replaces the uniform draw by ``k`` rows of a given data set
    (``f`` is then not used and may be None; ``[lo, hi]`` only scales the inputs), as
    :mod:`ddma.methods.network_compression` does for a finite table.
    """
    if scale not in (True, False, "common"):
        raise ValueError("scale must be True, False or 'common'")
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    d = lo.size

    def sample():
        if draw is not None:
            z, y = draw(rng, int(batch))
            return np.asarray(z, float), np.asarray(y, float).reshape(len(z), -1)
        z = lo + (hi - lo) * rng.random((int(batch), d))
        return z, np.asarray(f(z), float).reshape(len(z), -1)

    Z, Y = sample()
    m = Y.shape[1]
    zc, zs = (0.5 * (lo + hi), 0.5 * (hi - lo)) if scale else (np.zeros(d), np.ones(d))
    zs = np.where(zs > 0, zs, 1.0)
    if scale:
        yc = 0.5 * (Y.min(axis=0) + Y.max(axis=0))
        ys = 0.5 * (Y.max(axis=0) - Y.min(axis=0))
        if scale == "common":
            ys = np.full(m, ys.max())
        ys = np.where(ys > 1e-12 * (1 + np.abs(yc)), ys, 1.0)
    else:
        yc, ys = np.zeros(m), np.ones(m)
    sizes = [d, *map(int, hidden), m]
    F = np.float32
    # PyTorch's default initialisation: uniform with bound 1 / sqrt(inputs of the layer)
    P = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        P.append(rng.uniform(-1, 1, (a, b)).astype(F) / F(np.sqrt(a)))
        P.append(rng.uniform(-1, 1, b).astype(F) / F(np.sqrt(a)))
    M1, M2 = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    L = len(sizes) - 1
    al = F(slope)
    X, T = ((Z - zc) / zs).astype(F), ((Y - yc) / ys).astype(F)
    for it in range(int(iterations)):
        if it and it % int(resample) == 0:
            Z, Y = sample()
            X, T = ((Z - zc) / zs).astype(F), ((Y - yc) / ys).astype(F)
        acts, masks = [X], []
        y = X
        for k in range(L):
            y = y @ P[2 * k] + P[2 * k + 1]
            if k < L - 1:
                g = np.where(y > 0, F(1), al)
                y = y * g
                masks.append(g)
                acts.append(y)
        e = y - T
        G = (2.0 / e.size) * e
        i, j = np.unravel_index(np.argmax(np.abs(e)), e.shape)
        G[i, j] += F(max_weight) * np.sign(e[i, j])
        grads = [None] * (2 * L)
        for k in range(L - 1, -1, -1):
            grads[2 * k] = acts[k].T @ G
            grads[2 * k + 1] = G.sum(axis=0)
            if k:
                G = (G @ P[2 * k].T) * masks[k - 1]
        norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads)))
        fac = F(min(1.0, clip / (norm + 1e-6)))
        cos = 0.5 * (1 + np.cos(np.pi * it / max(1, int(iterations))))
        eta = final_rate + (rate - final_rate) * cos
        c1, c2 = 1 - 0.9 ** (it + 1), 1 - 0.999 ** (it + 1)
        for q, g in enumerate(grads):
            g = g * fac
            M1[q] += F(0.1) * (g - M1[q])
            M2[q] += F(0.001) * (g * g - M2[q])
            P[q] *= F(1 - eta * weight_decay)
            P[q] -= F(eta / c1) * M1[q] / (np.sqrt(M2[q] / F(c2)) + F(1e-8))
    W = [p.astype(float).T for p in P[0::2]]
    B = [p.astype(float) for p in P[1::2]]
    B[0] = B[0] - W[0] @ (zc / zs)
    W[0] = W[0] / zs
    B[-1] = B[-1] * ys + yc
    W[-1] = W[-1] * ys[:, None]
    return NeuralNetwork(W, B, slope=slope)
