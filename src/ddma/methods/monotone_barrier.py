"""Monotone barrier certificates on a monotone embedding: learn, check, control.

Implements Sec. V-B and the example of Sec. VI of [makdesi_hierarchical] on top of
:mod:`ddma.methods.monotone_hierarchy`.

A barrier :math:`\\mathcal B` is non-decreasing in the abstract state. Its set
:math:`S = \\{\\hat x : \\hat x_1 + \\hat x_2 \\ge 0, \\mathcal B(\\hat x) \\le 0\\}` must lie in
the tightened safe set, and some admissible input must keep the abstract state in it (23).

- :class:`MonotoneNetwork`: non-negative weights and non-decreasing activations, a third of each
  layer convex (:math:`\\max(y, 0)`), concave (:math:`\\min(y, 0)`) and saturating (y clipped to
  [-1, 1]).
- :func:`safety_values` labels abstract states (training only, nothing is claimed).
- :func:`certify`: the finite check of (24). Boxes of abstract states are split until each one
  is outside S or has an input that keeps its upper corner in S.
- :func:`learn_barrier`: label, fit, train on (23) itself, check.
- :class:`HierarchicalController`: the closed loop of Prop. 2.

The source prints neither its labels, loss, optimiser nor cover; those here are choices of this
module. Training on the states where the condition fails is common for learned certificates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core import Assumption, Citation, Guarantee, SpecificationSatisfied
from .monotone_hierarchy import SOURCE, HierarchicalModel, lift
from .network_training import Adam

__all__ = [
    "CertifiedBarrier",
    "Check",
    "HierarchicalController",
    "MonotoneBarrier",
    "MonotoneNetwork",
    "certify",
    "fit_monotone_network",
    "input_cells",
    "learn_barrier",
    "refine",
    "safety_values",
]

#: a barrier value counts as at most 0 only below minus this number, and as positive only above
#: it. For states of ordinary size this is far above the rounding error of one evaluation of a
#: network of the sizes used here (about 1e-16); with states of 1e8 it is not, so choose the units
MARGIN = 1e-9


# ------------------------------------------------------------------------------------ network


def _activate(y):
    a, b = y.shape[1] // 3, 2 * (y.shape[1] // 3)
    out = np.clip(y, -1.0, 1.0)
    out[:, :a] = np.maximum(y[:, :a], 0.0)
    out[:, a:b] = np.minimum(y[:, a:b], 0.0)
    return out


def _slopes(y):
    a, b = y.shape[1] // 3, 2 * (y.shape[1] // 3)
    out = (np.abs(y) < 1.0).astype(float)
    out[:, :a] = y[:, :a] > 0
    out[:, a:b] = y[:, a:b] < 0
    return out


class MonotoneNetwork:
    """A network that is non-decreasing in every input: weights ``>= 0`` and mixed convex,
    concave and saturating units in each hidden layer. One output."""

    def __init__(self, weights, biases):
        self.weights = [np.array(W, float) for W in weights]
        self.biases = [np.array(b, float).reshape(-1) for b in biases]
        if len(self.weights) != len(self.biases) or not self.weights:
            raise ValueError("give one weight matrix and one bias vector per layer")
        for k, (W, b) in enumerate(zip(self.weights, self.biases)):
            if W.ndim != 2 or W.shape[0] != b.size:
                raise ValueError(f"layer {k}: shapes {W.shape} and {b.shape} do not fit")
            if k and W.shape[1] != self.weights[k - 1].shape[0]:
                raise ValueError(f"layer {k} does not fit the layer before")
            if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
                raise ValueError(f"layer {k} has weights that are not finite")
            if np.any(W < 0):
                raise ValueError(f"layer {k} has negative weights: not monotone")
        if self.weights[-1].shape[0] != 1:
            raise ValueError("a barrier network has one output")

    @property
    def n_in(self) -> int:
        """Number of inputs."""
        return self.weights[0].shape[1]

    @property
    def hidden(self) -> tuple:
        """Widths of the hidden layers."""
        return tuple(b.size for b in self.biases[:-1])

    @property
    def size(self) -> int:
        """Number of weights and biases."""
        return sum(W.size for W in self.weights) + sum(b.size for b in self.biases)

    def __call__(self, z) -> np.ndarray:
        """Values at the rows ``z``."""
        return self._forward(np.atleast_2d(np.asarray(z, float)))[0]

    def _forward(self, y):
        tape, last = [], len(self.weights) - 1
        for k, (W, b) in enumerate(zip(self.weights, self.biases)):
            before = y
            y = y @ W.T + b
            tape.append((before, None if k == last else _slopes(y)))
            if k < last:
                y = _activate(y)
        return y[:, 0], tape

    def _gradients(self, tape, g):
        G, out = g[:, None], []
        for k in range(len(self.weights) - 1, -1, -1):
            before, slope = tape[k]
            if slope is not None:
                G = G * slope
            out[:0] = [G.T @ before, G.sum(axis=0)]
            G = G @ self.weights[k]
        return out


def fit_monotone_network(
    z, values, *, hidden=(60, 60), rounds=5000, batch=512, rate=0.01, band=None, seed=0
):
    """Fit a :class:`MonotoneNetwork` to ``values`` at the rows ``z``.

    Weighted mean squared error (states with a value within ``band`` of 0 count up to 21 times,
    because they decide where S ends; default: a fifth of the spread of the values), Adam with a
    falling step size, and negative weights set to 0 after each step."""
    z, values = np.asarray(z, float), np.asarray(values, float).reshape(-1)
    rng = np.random.default_rng(seed)
    sizes = (z.shape[1], *hidden, 1)
    net = MonotoneNetwork(
        [np.abs(rng.normal(0, 1, (b, a))) / a for a, b in zip(sizes[:-1], sizes[1:])],
        [rng.uniform(-1, 1, b) * (b > 1) for b in sizes[1:]],
    )
    scale = max(float(np.std(values)), 1e-6)
    t = values / scale
    weight = 1.0 + 20.0 * np.exp(-((values / (band or 0.2 * scale)) ** 2))
    opt = Adam(net, rate=rate, clip=10.0)
    for i in range(int(rounds)):
        idx = rng.integers(len(z), size=min(batch, len(z)))
        y, tape = net._forward(z[idx])
        g = 2 * weight[idx] * (y - t[idx]) / len(idx)
        fall = 0.005 + 0.995 * 0.5 * (1 + np.cos(np.pi * i / rounds))
        opt.step(net._gradients(tape, g), rate * fall)
        for W in net.weights:
            np.maximum(W, 0.0, out=W)
    net.weights[-1] *= scale
    net.biases[-1] *= scale
    return net


# ------------------------------------------------------------------------------------ barrier


@dataclass(frozen=True, eq=False)
class MonotoneBarrier:
    """:math:`\\mathcal B(\\hat x) = N(\\hat x) + s` with a non-decreasing network N
    (``network``) and a level s (``shift``). A larger s gives a smaller set S."""

    network: MonotoneNetwork
    shift: float = 0.0

    def __call__(self, x_hat) -> np.ndarray:
        """Values at rows of abstract states."""
        return self.network(x_hat) + self.shift

    def contains_state(self, x) -> np.ndarray:
        """Which rows of states have :math:`\\mathcal B(z, -z) \\le 0`. For the certified set
        :math:`S_0` they must also lie in the tightened safe box
        (:meth:`CertifiedBarrier.contains`)."""
        return self(lift(np.atleast_2d(np.asarray(x, float)))) <= 0


def _grid(axes) -> np.ndarray:
    return np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)


def input_cells(model: HierarchicalModel, per_axis: int = 5, size: float = 0.01) -> np.ndarray:
    """Upper corners (b, -a) of the abstract input cells "all intervals inside [a, b]".

    The boxes [a, b] stand on a grid of ``per_axis`` points per axis that reaches both ends of the
    tightened input box; their sides are the fraction ``size`` of its sides. An input cell whose
    upper corner passes the check passes for every interval in it (24)."""
    U = model.tight_inputs
    side = size * (U.hi - U.lo)
    a = _grid([np.linspace(p, q, per_axis) for p, q in zip(U.lo, U.hi - side)])
    return np.hstack([np.minimum(a + side, U.hi), -a])


def _best(barrier, model, x_hat, inputs, chunk=100_000):
    """Smallest barrier value after one step over the rows of ``inputs``, and its row."""
    drift = model.step(x_hat, np.zeros((1, inputs.shape[1])))
    push = inputs @ model.abstract.B.T
    value, arg = np.empty(len(x_hat)), np.empty(len(x_hat), int)
    size = max(1, chunk // len(inputs))
    for i in range(0, len(x_hat), size):
        y = drift[i : i + size, None, :] + push[None]
        b = barrier(y.reshape(-1, y.shape[2])).reshape(y.shape[:2])
        arg[i : i + size] = b.argmin(axis=1)
        value[i : i + size] = b.min(axis=1)
    return value, arg


# ------------------------------------------------------------------------------------ check


@dataclass(frozen=True)
class Check:
    """Result of :func:`certify`: ``holds``, the number of state boxes that got an input
    (``boxes``) and of boxes looked at (``visited``), the longest side of the smallest box that
    got an input (``smallest``), the upper end of the region that was covered (``region``), when
    it fails the corners of boxes that were not settled (``failed``), and what was checked
    (``barrier``, ``model``, ``inputs``)."""

    holds: bool
    boxes: int
    visited: int
    smallest: float
    region: np.ndarray
    failed: np.ndarray
    barrier: MonotoneBarrier
    model: HierarchicalModel
    inputs: np.ndarray


def _region(model) -> np.ndarray:
    """The upper end d of the region that :func:`certify` covers: the corner of (21), or the state
    one step later under the largest abstract input where that is larger."""
    U, c = model.tight_inputs, model.corner
    return np.maximum(c, model.step(c[None], np.concatenate([U.hi, -U.lo])[None])[0])


def certify(
    barrier: MonotoneBarrier,
    model: HierarchicalModel,
    inputs,
    *,
    smallest: float = 0.005,
    max_boxes: int = 1_000_000,
    max_failed: int = 1000,
) -> Check:
    """Check the conditions of a monotone barrier certificate with finitely many corners (24).

    ``inputs``: rows of admissible abstract inputs (:func:`input_cells`). The cover is of the
    bounded region :math:`\\hat x \\le d` of nonempty intervals, where d is so large that one step
    from the tightened safe set ends in the region for every admissible input. S means its part in
    this region. Two things are shown for it:

    - S lies in the tightened safe set (21);
    - for each state of S one of ``inputs`` leads into S again (23).

    A box [p, q] is dropped when it holds no nonempty interval or when the barrier is above
    ``MARGIN`` at its lower corner (then it is above 0 on the whole box). It is done when it lies in
    the tightened safe set and one input takes its upper corner to a barrier value of at most
    ``-MARGIN``. Any other box is halved, down to the side ``smallest``.

    The weights of the network are made read-only, so that the result stays true."""
    inputs = np.atleast_2d(np.array(inputs, float))
    inputs.setflags(write=False)
    n, m = model.concrete.n_x, model.concrete.n_u
    U = model.tight_inputs
    slack = 1e-12 * (1 + np.abs(U.hi) + np.abs(U.lo))
    if (
        inputs.shape[1] != 2 * m
        or not np.all(np.isfinite(inputs))
        or np.any(inputs[:, :m] > U.hi + slack)
        or np.any(-inputs[:, m:] < U.lo - slack)
        or np.any(inputs[:, :m] + inputs[:, m:] < 0)
    ):
        raise ValueError("inputs must be nonempty intervals inside the tightened input box")
    if barrier.network.n_in != 2 * n:
        raise ValueError("the barrier must take the abstract state")
    if not np.isfinite(barrier.shift):
        raise ValueError("the shift of the barrier must be finite")
    for part in (*barrier.network.weights, *barrier.network.biases):
        part.setflags(write=False)
    c, d = model.corner, _region(model)
    hi = d[None].copy()
    lo = -np.concatenate([d[n:], d[:n]])[None]
    last = np.zeros(1, int)  # the best input known for each box, handed down when it is halved
    done = visited = turn = 0
    side = float("inf")
    failed = np.empty((0, 2 * n))
    while len(hi):
        visited += len(hi)
        # a nonempty interval below q has x_1 >= -x_2 >= -q_2 and x_2 >= -x_1 >= -q_1
        lo = np.maximum(lo, -np.hstack([hi[:, n:], hi[:, :n]]))
        keep = np.all(lo <= hi, axis=1)
        lo, hi, last = lo[keep], hi[keep], last[keep]
        keep = ~(barrier(lo) > MARGIN) if len(lo) else np.zeros(0, bool)
        lo, hi, last = lo[keep], hi[keep], last[keep]
        if not len(hi):
            break
        ok = np.all(hi <= c, axis=1)
        small = (hi - lo).max(axis=1) <= smallest
        if ok.any():
            # most boxes keep the input of the box they come from: all inputs only now and then
            trial = np.flatnonzero(ok)
            value = barrier(model.step(hi[trial], inputs[last[trial]]))
            ok[trial] = value <= -MARGIN
            again = trial[(value > -MARGIN) & (small[trial] | (turn % (2 * n) == 0))]
            if len(again):
                value, last[again] = _best(barrier, model, hi[again], inputs)
                ok[again] = value <= -MARGIN
        turn += 1
        done += int(ok.sum())
        if ok.any():
            side = min(side, float((hi[ok] - lo[ok]).max(axis=1).min()))
        lo, hi, last = lo[~ok], hi[~ok], last[~ok]
        if not len(hi):
            break
        across = (lo < c) & (hi > c)
        width = hi - lo
        stuck = (width.max(axis=1) <= smallest) & ~across.any(axis=1)
        if visited + 2 * len(hi) > max_boxes:
            stuck[:] = True
        failed = np.vstack([failed, hi[stuck]])
        lo, hi, last, width, across = (v[~stuck] for v in (lo, hi, last, width, across))
        if not len(hi) or len(failed) >= max_failed:
            break
        # first cut along the sides of the tightened safe set, then in the middle
        first = across.any(axis=1)
        axis = np.where(first, across.argmax(axis=1), width.argmax(axis=1))
        rows = np.arange(len(hi))
        cut = np.where(first, c[axis], 0.5 * (lo[rows, axis] + hi[rows, axis]))
        lo2, hi1 = lo.copy(), hi.copy()
        lo2[rows, axis], hi1[rows, axis] = cut, cut
        lo, hi, last = np.vstack([lo, lo2]), np.vstack([hi1, hi]), np.tile(last, 2)
    holds = not len(failed) and done > 0
    return Check(holds, done, visited, side, d, failed, barrier, model, inputs)


# ------------------------------------------------------------------------------------ learning


def safety_values(x_hat, model: HierarchicalModel, *, steps: int = 20, slack: float = 0.0):
    """Label abstract states: the smallest t for which some abstract inputs keep
    :math:`\\hat x_k \\le \\hat c_\\gamma + t` for k = 0..``steps``, when each step also adds
    ``slack`` to every coordinate. A value at most 0 means "stays in the tightened set".

    One linear program per state (SciPy, HiGHS), solved in groups. Labels only guide the
    training."""
    from scipy.optimize import linprog
    from scipy.sparse import block_diag, coo_matrix

    x_hat = np.atleast_2d(np.asarray(x_hat, float))
    s, U, c = model.abstract, model.tight_inputs, model.corner
    m, d = 2 * model.concrete.n_u, len(c)
    push = model.step(np.zeros((1, d)), np.zeros((1, m)))[0] + slack
    # rows: A^k x_hat + sum_j A^(k-1-j) B u_j + offset_k - t <= c, and nonempty input intervals
    powers = [np.eye(d)]
    for _ in range(steps):
        powers.append(s.A @ powers[-1])
    blocks, offsets, offset = [], [], np.zeros(d)
    for k in range(steps + 1):
        row = [powers[k - 1 - j] @ s.B if j < k else np.zeros((d, m)) for j in range(steps)]
        blocks.append(np.hstack([*row, -np.ones((d, 1))]))
        offsets.append(offset)
        offset = s.A @ offset + push
    nonempty = np.kron(np.eye(steps), -np.hstack([np.eye(m // 2)] * 2))
    blocks.append(np.hstack([nonempty, np.zeros((len(nonempty), 1))]))
    G = coo_matrix(np.vstack(blocks))
    free = np.vstack([*powers, np.zeros((len(nonempty), d))])
    limit = np.concatenate(
        [np.tile(c, steps + 1) - np.concatenate(offsets), np.zeros(len(nonempty))]
    )
    cost = np.zeros(steps * m + 1)
    cost[-1] = 1.0
    top = np.concatenate([U.hi, -U.lo])
    low = -np.concatenate([-U.lo, U.hi])
    bounds = [*(list(zip(low, top)) * steps), (None, None)]
    out, group = np.empty(len(x_hat)), 50
    for i in range(0, len(x_hat), group):
        part = x_hat[i : i + group]
        k = len(part)
        res = linprog(
            np.tile(cost, k),
            A_ub=block_diag([G] * k, format="csc"),
            b_ub=(limit - part @ free.T).ravel(),
            bounds=bounds * k,
            method="highs",
        )
        if res.status != 0:
            raise RuntimeError(f"the label program was not solved: {res.message}")
        out[i : i + group] = res.x.reshape(k, -1)[:, -1]
    return out


def _training_states(model, count, rng):
    """Intervals inside the tightened safe set, widened by a twelfth so that the network also sees
    states outside. A quarter are single points; the others have every width equally often."""
    C = model.tight_safe
    half = 0.5 * (C.hi - C.lo)
    r = rng.uniform(0, 1, (count, len(half))) * half
    r[: count // 4] = 0.0
    z = 0.5 * (C.hi + C.lo) + rng.uniform(-1, 1, r.shape) * (13 / 12 * half - r)
    return np.hstack([z + r, r - z])


def _edge_states(model, count, rng):
    """Single points on the border of the tightened safe set, where the barrier must be positive."""
    C = model.tight_safe
    z = rng.uniform(C.lo, C.hi, (count, len(C.lo)))
    rows, axis = np.arange(count), rng.integers(len(C.lo), size=count)
    z[rows, axis] = np.where(rng.random(count) < 0.5, C.lo[axis], C.hi[axis])
    return lift(z)


def _excess(here, there, margin, band):
    """How far the best next value misses "``margin`` below the value now, or below ``-band``",
    for states whose value is near 0 (others: 0)."""
    out = np.maximum(there - np.maximum(here, -band) + margin, 0.0)
    return out * ((here < band) & (here > -3 * band))


def refine(barrier, model, x_hat, values, inputs, *, margin, band, rounds=4000, seed=0, hard=None):
    """Train the network of ``barrier`` on the conditions themselves and return the new barrier.

    For states whose network value is within ``band`` of 0, the value after the best of
    ``inputs`` should be ``margin`` below the value now (or below ``-band``), and on the border
    of the tightened safe set the value should be at least ``margin``; the squared misses are
    the loss, with a small pull towards the labels. Eight times during the training, many new
    states are drawn and those with the largest miss join the training; a third of
    each step uses the states ``hard``, for example those where a check failed."""
    rng = np.random.default_rng(seed)
    net = MonotoneNetwork(barrier.network.weights, barrier.network.biases)
    now = MonotoneBarrier(net)
    scale = max(float(np.std(values)), 1e-9)
    near = x_hat[np.abs(values) < 3 * band]
    if not len(near):
        raise RuntimeError("no training state has a label near 0")
    known = near if hard is None or not len(hard) else np.asarray(hard, float)
    hard = near
    push = inputs @ model.abstract.B.T
    still = np.zeros((1, inputs.shape[1]))
    opt, size, every = Adam(net, rate=1e-3, clip=1.0), 192, max(1, int(rounds) // 16)
    for i in range(int(rounds)):
        if i % every == 0:
            pool = _training_states(model, 40_000, rng)
            here = net(pool)
            keep = np.abs(here) < 3 * band
            pool, here = pool[keep], here[keep]
            if len(pool):
                miss = _excess(here, _best(now, model, pool, inputs)[0], margin, band)
                worst = np.argsort(-miss)[: min(1000, int((miss > 0).sum()))]
                hard = np.vstack([hard[-4000:], pool[worst]])
        third = size // 3
        picks = (near, rng.integers(len(near), size=third)), (hard, _late(rng, len(hard), third))
        picks += ((known, rng.integers(len(known), size=third)),)
        x = np.vstack([states[rows] for states, rows in picks])
        y = model.step(x, still)[:, None] + push[None]
        after = net(y.reshape(-1, y.shape[2])).reshape(y.shape[:2])
        y = y[np.arange(size), after.argmin(axis=1)]
        j = rng.integers(len(x_hat), size=256)
        edge = _edge_states(model, third, rng)
        p, tape = net._forward(np.vstack([x, y, edge, x_hat[j]]))
        here, there, border = p[:size], p[size : 2 * size], p[2 * size : 2 * size + third]
        pull = p[2 * size + third :] - values[j]
        excess = _excess(here, there, margin, band)
        low = np.maximum(margin - border, 0.0)
        weight = 0.0125 * (1 + 20 * np.exp(-((values[j] / band) ** 2)))
        g = np.concatenate([-excess * (here > -band), excess, -low, weight * pull])
        g *= 2 / (size * scale)
        fall = 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * i / rounds))
        opt.step(net._gradients(tape, g), 1e-3 * fall)
        for W in net.weights:
            np.maximum(W, 0.0, out=W)
    return now


def _counterexamples(barrier, model, inputs, rng, count=60_000):
    """States of S, found by drawing at random, from which none of ``inputs`` leads into S. Far
    cheaper than :func:`certify`, which is only worth trying when there are none."""
    x_hat = _training_states(model, count, rng)
    x_hat = x_hat[barrier(x_hat) <= 0]
    if not len(x_hat):
        return x_hat
    bad = _best(barrier, model, x_hat, inputs)[0] > 0
    return x_hat[bad | np.any(x_hat > model.corner, axis=1)]


def _late(rng, count, size):
    """Random rows of a list, the last 1000 as often as all others together."""
    return np.where(
        rng.random(size) < 0.5,
        rng.integers(count, size=size),
        rng.integers(max(0, count - 1000), count, size=size),
    )


@dataclass(frozen=True, eq=False)
class CertifiedBarrier:
    """A barrier that passed :func:`certify`, with the model, the inputs and the check.

    The certified initial set :math:`S_0` holds the states z of the tightened safe box with
    :math:`\\mathcal B(z, -z) \\le 0`."""

    barrier: MonotoneBarrier
    model: HierarchicalModel
    inputs: np.ndarray
    check: Check

    def __post_init__(self):
        if self.check.barrier is not self.barrier or self.check.model is not self.model:
            raise ValueError("the check belongs to another barrier or model")
        if not np.array_equal(self.inputs, self.check.inputs):
            raise ValueError("the check was made with other inputs")
        object.__setattr__(self, "inputs", self.check.inputs)  # the read-only ones
        if not self.check.holds:
            raise ValueError("the check of the barrier did not succeed")

    @property
    def guarantee(self) -> Guarantee:
        """Safe for ever (Prop. 2 of the source)."""
        relation, _ = self.model.as_abstraction().guarantees
        return Guarantee(
            SpecificationSatisfied(
                "from every state z of the tightened safe box with B(z, -z) <= 0 the state stays "
                "in the safe box and the input in U at every step, for every disturbance in W",
            ),
            assumptions=(
                Assumption(
                    "barrier",
                    "conditions (21) and (23) for the states that one step from the tightened "
                    f"safe set can reach, checked at the corners of {self.check.boxes} boxes, with "
                    "abstract inputs that are nonempty intervals inside U_eta",
                    parameters={"boxes": self.check.boxes, "smallest_box": self.check.smallest},
                ),
                Assumption(
                    "rounding",
                    f"the check asks for a margin of {MARGIN:g}; rounding itself is not certified",
                    certified=False,
                ),
            ),
            depends_on=(relation,),
            sources=(Citation(SOURCE, "Sec. V, Prop. 2, eqs. (21)-(24)"),),
            status="published",
        )

    def contains(self, x) -> np.ndarray:
        """Which rows of states lie in the certified initial set :math:`S_0`."""
        x = np.atleast_2d(np.asarray(x, float))
        return np.asarray(self.model.tight_safe.contains(x), bool) & self.barrier.contains_state(x)

    def safe_input(self, x):
        """The first input of the controller started at the state x, or None outside :math:`S_0`."""
        u, has = self.safe_inputs(np.asarray(x, float).reshape(1, -1))
        return u[0] if has[0] else None

    def safe_inputs(self, x):
        """``(u, has)`` for the rows of x: the first inputs of the controller started there."""
        x = np.atleast_2d(np.asarray(x, float))
        has, m = self.contains(x), self.model.concrete.n_u
        u = np.full((len(x), m), np.nan)
        if has.any():
            _, arg = _best(self.barrier, self.model, lift(x[has]), self.inputs)
            u[has] = 0.5 * (self.inputs[arg][:, :m] - self.inputs[arg][:, m:])
        return u, has

    def safe_cells(self, x_hat, cells) -> np.ndarray:
        """Which rows of ``cells`` (:func:`input_cells`, not checked here) lead from one abstract
        state of S into S again."""
        x_hat = np.asarray(x_hat, float).reshape(1, -1)
        return self.barrier(self.model.step(x_hat, np.atleast_2d(cells))) <= 0

    def area(self, points: int = 2000) -> float:
        """Area of :math:`S_0` for two states (midpoint rule, ``points`` per axis)."""
        C = self.model.tight_safe
        if len(C.lo) != 2:
            raise ValueError("the area is for two states")
        step = (C.hi - C.lo) / points
        z = _grid([a + h * (np.arange(points) + 0.5) for a, h in zip(C.lo, step)])
        hits = sum(self.contains(p).sum() for p in np.array_split(z, 20))
        return float(hits * step.prod())


def learn_barrier(
    model: HierarchicalModel,
    *,
    hidden=(60, 60),
    samples: int = 6000,
    steps: int = 20,
    rounds: int = 3000,
    refine_rounds: int = 3000,
    inputs_per_axis: int = 5,
    slack: float = 0.022,
    margin: float = 0.025,
    band: float = 0.1,
    levels=(0.025, 0.05),
    smallest: float = 0.005,
    max_boxes: int = 1_000_000,
    attempts: int = 8,
    seed: int = 0,
) -> CertifiedBarrier:
    """Label, fit, refine and check a barrier; the first of ``levels`` that passes is returned.

    ``slack`` (labels), ``margin`` and ``band`` (:func:`refine`), ``levels`` and ``smallest``
    (:func:`certify`) are fractions of the smallest half-side of the tightened safe set. When no
    level passes, the training goes on with the states where the check failed, up to ``attempts``
    times; then this raises ``RuntimeError``, and nothing is claimed. It also raises when no
    training state can be kept in the tightened safe set for ``steps`` steps."""
    C = model.tight_safe
    unit = 0.5 * float(np.min(C.hi - C.lo))
    z = _training_states(model, samples, np.random.default_rng(seed))
    values = safety_values(z, model, steps=steps, slack=slack * unit)
    if values.min() > 0:
        raise RuntimeError(f"no training state can be kept in the tightened set for {steps} steps")
    network = fit_monotone_network(
        z, values, hidden=hidden, rounds=rounds, band=band * unit, seed=seed
    )
    inputs = input_cells(model, inputs_per_axis)
    barrier = MonotoneBarrier(network)
    rng = np.random.default_rng(seed)
    failed = np.empty((0, z.shape[1]))
    for attempt in range(attempts):
        barrier = refine(
            barrier,
            model,
            z,
            values,
            inputs,
            margin=margin * unit,
            band=band * unit,
            rounds=refine_rounds,
            seed=seed + attempt,
            hard=failed,
        )
        for level in levels:
            barrier = replace(barrier, shift=float(level) * unit)
            bad = _counterexamples(barrier, model, inputs, rng)
            if not len(bad):
                check = certify(
                    barrier, model, inputs, smallest=smallest * unit, max_boxes=max_boxes
                )
                if check.holds:
                    return CertifiedBarrier(barrier, model, inputs, check)
                bad = check.failed
            # train again with the states where the check failed
            failed = np.vstack([failed[-6000:], bad[rng.permutation(len(bad))[:1500]]])
    raise RuntimeError("no level of the learned barrier passed the check")


# ------------------------------------------------------------------------------------ control


class HierarchicalController:
    """The closed loop of Prop. 2. Memory: the abstract state.

    ``start(x, x_hat)`` needs :math:`\\hat x_0 \\in S` and :math:`V(x_0, \\hat x_0) \\le
    \\bar\\gamma_w`; without ``x_hat`` it takes :math:`\\hat x_0 = (x_0, -x_0)`, which needs
    :math:`x_0 \\in S_0`. ``act(x)`` returns the input for the current state and moves the abstract
    state."""

    def __init__(self, certified: CertifiedBarrier):
        self.certified = certified
        self.state = None

    def start(self, x, x_hat=None) -> None:
        """Start at the concrete state ``x``."""
        self.state = None
        c, x = self.certified, np.asarray(x, float).reshape(-1)
        x_hat = lift(x) if x_hat is None else np.array(x_hat, float).reshape(-1)
        n = len(x)
        inside = np.all(x_hat <= c.model.corner) and np.all(x_hat[:n] + x_hat[n:] >= 0)
        if not inside or not c.barrier(x_hat)[0] <= 0:
            raise ValueError(f"the abstract state {x_hat} is not in the certified set")
        # the rounding of the midpoint, which would decide when the radius is 0
        room = 1e-12 * (c.model.tracking.radius + c.model.tracking.size(np.abs(x_hat).max()))
        if c.model.tracking.value(x, x_hat) > c.model.tracking.radius + room:
            raise ValueError("the state is too far from the abstract state")
        self.state = x_hat

    def act(self, x) -> np.ndarray:
        """The input at ``x``."""
        if self.state is None:
            raise RuntimeError("call start first")
        c = self.certified
        value, arg = _best(c.barrier, c.model, self.state[None], c.inputs)
        if not value[0] <= 0:
            raise RuntimeError("no input keeps the abstract state: the check does not cover it")
        u_hat = c.inputs[arg[0]]
        u = c.model.interface.concrete_inputs(x, self.state, u_hat)
        self.state = c.model.step(self.state[None], u_hat[None])[0]
        return u
