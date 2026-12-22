"""Networks that store a grid abstraction and its controller (Majumdar et al. 2023).

Method of Majumdar, Salamati and Soudjani, "Neural Abstraction-Based Controller Synthesis
and Deployment" (ACM TECS 22(5s), 2023, [majumdar2023neural]). A grid abstraction has one
box of successor cells per pair (cell q, input p). A network is trained on all pairs and
then **compared with the abstraction at every pair**, so what is stored is known to contain
every transition of the pairs it enables:

- :func:`compress_corners` (Sec. 3.1, Alg. 1): the network returns the centre and the radius
  of the box; the largest error over all pairs is added to the radius (eqs. (6)-(8));
- :func:`compress_indices` (Sec. 3.2, Alg. 2): the network returns scores for the index of
  the first and last cell on every axis; pairs with a wrong answer go to a table
  (eqs. (13)-(17)).

Either result is a store; :class:`CompressedAbstraction` reads it as a grid abstraction whose
transitions are computed on demand, so every solver of ddma works on it. Its pairs have
every transition of the original (Lemma 3.1), and "x lies in the cell" stays a feedback
refinement relation (R-0111).

:func:`candidate_reach_avoid` is the synthesis of Sec. 3.3 (Alg. 3), which finds the cells to
examine with a second network for the predecessors; :func:`compress_controller` is the
controller compression of Sec. 4 (Alg. 4): a network that names one input per cell and a
table for the cells where that input is not allowed.

The networks are ReLU networks (:mod:`ddma.methods.neural_network`), stored in single
precision; the comparison is made with the stored weights, evaluated in double precision.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass

import numpy as np

from ..core.finite import _bad_in_boxes, _summed_area
from ..core.guarantees import Citation
from .neural_network import NeuralNetwork, fit_network
from .symbolic import GridAbstraction, _index_boxes, _index_boxes_edges

__all__ = [
    "AbstractionBoxes",
    "CompressedAbstraction",
    "CompressedController",
    "CornerStore",
    "IndexStore",
    "OracleBoxes",
    "PredecessorBoxes",
    "candidate_reach_avoid",
    "compress_controller",
    "compress_corners",
    "compress_indices",
    "mismatch_rate",
]

KEY = "majumdar2023neural"
SOURCE = Citation(KEY, "Sec. 3.1, Alg. 1, eqs. (6)-(9), Lemma 3.1; Sec. 3.2, Alg. 2")
_CHUNK = 1 << 17
#: a class is read from the scores only when it leads by this much, relative to the largest
#: score, so that rounding cannot change the answer between the check and the use
_LEAD = 1e-9


def _single(net: NeuralNetwork) -> NeuralNetwork:
    """The network with its weights rounded to single precision (what is stored)."""
    f = np.float32
    return NeuralNetwork(
        [W.astype(f) for W in net.weights],
        [b.astype(f) for b in net.biases],
        slope=net.slope,
        activation=net.activation,
    )


# --------------------------------------------------------------------------------- data
class _Pairs:
    """All pairs (cell, input) of a grid, with one box per pair. ``grid``: the state
    partition; ``points`` (n_p, m): the input points; ``domain`` ``(lo, hi)``: the box on
    which pairs are enabled (a pair whose box leaves it is disabled)."""

    def __init__(self, grid, points, domain=None):
        self.grid = grid
        self.points = np.atleast_2d(np.asarray(points, float))
        self.shape = np.asarray(grid.shape)
        self.n_q, self.n_p = int(grid.n_cells), len(self.points)
        self.domain = (grid.lo, grid.hi) if domain is None else domain
        self._corner_lo = [np.asarray(e[:-1], float) for e in grid.edges]
        self._corner_hi = [np.asarray(e[1:], float) for e in grid.edges]
        try:
            self._lattice = grid.lattice()
        except (ValueError, AttributeError):
            self._lattice = None

    @property
    def n_pairs(self) -> int:
        """Number of pairs."""
        return self.n_q * self.n_p

    def cells(self, q):
        """``(lo, hi)`` of the cells ``q``."""
        idx = np.unravel_index(np.asarray(q), tuple(self.shape))
        return (
            np.stack([c[i] for c, i in zip(self._corner_lo, idx)], axis=1),
            np.stack([c[i] for c, i in zip(self._corner_hi, idx)], axis=1),
        )

    def features(self, q, p):
        """The network's argument: cell centre and input point (the source's Fig. 5)."""
        lo, hi = self.cells(q)
        return np.hstack([0.5 * (lo + hi), self.points[np.asarray(p)]])

    def feature_box(self):
        """``(lo, hi)`` of all arguments."""
        c = [0.5 * (a + b) for a, b in zip(self._corner_lo, self._corner_hi)]
        return (
            np.r_[[a[0] for a in c], self.points.min(axis=0)],
            np.r_[[a[-1] for a in c], self.points.max(axis=0)],
        )

    def cells_met(self, blo, bhi):
        """``(inside, first, last)``: whether each box lies in the domain, and the index box
        of the closed cells it meets, clipped to the grid."""
        if self._lattice is not None:
            lo_g, w = self._lattice
            return _index_boxes(blo, bhi, lo_g, w, self.shape, *self.domain)
        return _index_boxes_edges(blo, bhi, self.grid.edges, *self.domain)

    def chunks(self):
        """All pairs in blocks: ``(flat, q, p)``."""
        for s in range(0, self.n_pairs, _CHUNK):
            flat = np.arange(s, min(s + _CHUNK, self.n_pairs))
            yield (flat, *np.divmod(flat, self.n_p))

    def boxes(self, q, p):  # pragma: no cover - abstract
        """``(present, lo, hi)``: which pairs have a box, and the boxes."""
        raise NotImplementedError


class OracleBoxes(_Pairs):
    """The boxes of a successor oracle (:class:`ddma.core.oracles.SuccessorOracle`):
    ``oracle.box_image`` of each cell and input point. They vary smoothly with the pair,
    which makes them easier to learn than cell indices, and none is stored. This is the
    data of the authors' code (centre and radius of the reachable set), where the paper's
    text takes the corners of the set of successor cells."""

    def __init__(self, oracle, grid, points, domain=None):
        super().__init__(grid, points, domain)
        self.oracle = oracle

    def boxes(self, q, p):
        """``(present, lo, hi)``: pairs whose box is finite are present."""
        lo, hi = self.cells(q)
        blo, bhi = self.oracle.box_image(lo, hi, self.points[np.asarray(p)])
        blo, bhi = np.asarray(blo, float), np.asarray(bhi, float)
        if blo.shape != lo.shape:
            raise ValueError("the oracle must return one box per pair")
        # a pair without a finite box has no known successors: it is disabled
        has = np.all(np.isfinite(blo) & np.isfinite(bhi) & (blo <= bhi), axis=1)
        return has, np.where(has[:, None], blo, 0.0), np.where(has[:, None], bhi, 0.0)


class _IndexBoxes(_Pairs):
    """Boxes given by the first and last cell of each pair: from the centre of the first to
    the centre of the last. A box that contains it meets every cell in between, and only
    those when it is larger by less than half a cell [elementary]."""

    def __init__(self, grid, points, present, first, last, domain=None):
        super().__init__(grid, points, domain)
        self.present = np.asarray(present, bool)
        self.first, self.last = first, last
        if self.present.shape != (self.n_q, self.n_p):
            raise ValueError("one row per cell and one column per input is needed")

    def boxes(self, q, p):
        """``(present, lo, hi)`` between the centres of the first and last cells."""
        f, g = self.first[q, p], self.last[q, p]
        c = [0.5 * (a + b) for a, b in zip(self._corner_lo, self._corner_hi)]
        return (
            self.present[q, p],
            np.stack([a[f[:, j]] for j, a in enumerate(c)], axis=1),
            np.stack([a[g[:, j]] for j, a in enumerate(c)], axis=1),
        )


class AbstractionBoxes(_IndexBoxes):
    """The successor boxes of a stored grid abstraction, from its tables alone, wherever
    they came from (the source's data set, eq. (4), without the half cell added to the
    radius). Disabled pairs have no box: they are kept as one bit per pair."""

    def __init__(self, abst):
        if getattr(abst, "lazy", False) or getattr(abst, "first", None) is None:
            raise ValueError("needs an abstraction with stored transitions")
        if getattr(abst, "parts_first", None) is not None or abst.has_exact_successors:
            raise ValueError("the successor sets must be boxes of cells (Sec. 2.3 of the source)")
        if len(getattr(abst, "periodic", ())):
            raise ValueError("periodic axes are not supported")
        dom = getattr(abst, "domain", None)
        super().__init__(
            abst.X, abst.U.points, abst.enabled, abst.first, abst.last,
            None if dom is None else (dom.lo, dom.hi),
        )  # fmt: skip


class PredecessorBoxes(_IndexBoxes):
    """The box around the predecessors of each pair (cell x', input p): all x with a
    transition from (x, p) to x', eqs. (2) and (5) of the source. The predecessors need not
    fill the box; it is their hull. Pairs without a predecessor are not ``present``.
    ``data`` gives the abstraction (:class:`OracleBoxes` or :class:`AbstractionBoxes`).
    Time O(number of transitions), memory O(|Q| |P| n)."""

    def __init__(self, data):
        n, nq, npi = len(data.shape), data.n_q, data.n_p
        small = np.int16 if data.shape.max() < 2**15 else np.int32
        first = np.full((n, nq * npi), np.iinfo(small).max, small)
        last = np.full((n, nq * npi), -1, small)
        shape = tuple(int(s) for s in data.shape)
        for _, q, p in data.chunks():
            ok, f, g = _true_cells(data, q, p)
            q, p, f, g = q[ok], p[ok], f[ok], g[ok]
            if not q.size:
                continue
            at = np.stack(np.unravel_index(q, shape)).astype(small)
            for step in np.ndindex(*(g - f + 1).max(axis=0)):
                t = f + np.asarray(step)
                k = np.flatnonzero(np.all(t <= g, axis=1))
                flat = np.ravel_multi_index(tuple(t[k].T), shape) * npi + p[k]
                for j in range(n):
                    np.minimum.at(first[j], flat, at[j][k])
                    np.maximum.at(last[j], flat, at[j][k])
        present = last[0] >= 0
        first[:, ~present] = 0
        last[:, ~present] = 0
        form = (nq, npi, n)
        super().__init__(
            data.grid, data.points, present.reshape(nq, npi),
            first.T.reshape(form), last.T.reshape(form), data.domain,
        )  # fmt: skip


def _true_cells(data, q, p):
    """``(enabled, first, last)`` of the abstraction itself."""
    if isinstance(data, _IndexBoxes):
        return data.present[q, p], data.first[q, p], data.last[q, p]
    has, lo, hi = data.boxes(q, p)
    ok, f, g = data.cells_met(lo, hi)
    return ok & has, f, g


# ------------------------------------------------------------------------------- stores
def _training(options):
    return {"hidden": (64, 64), "iterations": 5000, "batch": 1024, "rate": 2e-3, **options}


def _draw(data, targets):
    """Random rows of the data set for :func:`fit_network`; pairs without a box are left
    out."""

    def draw(rng, k):
        rows = [], []
        have = 0
        for _ in range(1000):
            q, p = np.divmod(rng.integers(data.n_pairs, size=k), data.n_p)
            has, lo, hi = data.boxes(q, p)
            q, p, lo, hi = q[has], p[has], lo[has], hi[has]
            rows[0].append(data.features(q, p))
            rows[1].append(targets(lo, hi))
            have += len(q)
            if have >= k:
                return np.concatenate(rows[0])[:k], np.concatenate(rows[1])[:k]
        raise ValueError("almost no pair has a box: nothing to train on")

    return draw


@dataclass(frozen=True, eq=False)
class CornerStore:
    """A network for the centre and the radius of each box, with its error over all pairs
    (Sec. 3.1). ``error`` (n,): added to the radius, the source's
    :math:`\\boldsymbol e`. ``disabled``: packed bits of the pairs without a box, or None."""

    data: _Pairs
    network: NeuralNetwork
    error: np.ndarray
    disabled: np.ndarray | None = None

    def boxes(self, q, p):
        """The corrected boxes (eqs. (7)-(8)): each contains the pair's own box."""
        n = len(self.data.shape)
        y = self.network(self.data.features(q, p))
        r = y[:, n:] + self.error
        return y[:, :n] - r, y[:, :n] + r

    def pair_boxes(self, q, p):
        """``(enabled, first, last)`` of pairs (eq. (9))."""
        q, p = np.asarray(q), np.asarray(p)
        ok, f, g = self.data.cells_met(*self.boxes(q, p))
        if isinstance(self.data, _IndexBoxes):
            # the stored pairs never leave X, so what sticks out of X holds no successor
            ok = np.ones(len(ok), bool)
        if self.disabled is None:
            return ok, f, g
        flat = q.astype(np.int64) * self.data.n_p + p
        off = (self.disabled[flat >> 3] >> (7 - (flat & 7))) & 1
        return ok & (off == 0), f, g

    @property
    def n_bytes(self) -> int:
        """Memory: weights and error in single precision, and the disabled pairs' bits."""
        bits = 0 if self.disabled is None else self.disabled.size
        return 4 * (self.network.n_parameters + self.error.size) + bits


def compress_corners(
    data, *, rng=None, network=None, correction: str = "corner", train_data=None, **training
) -> CornerStore:
    """Alg. 1 of the source: train a network on the boxes of ``data`` and correct it by its
    largest error over all pairs.

    ``correction``: ``"corner"`` (default, the authors' code): the largest distance by which
    a corner of the box sticks out of the network's box; ``"sum"``: eq. (6), the largest
    error of the centre plus that of the radius, never smaller. ``network``: use this one
    and do not train. ``train_data``: train on these boxes instead (for the predecessors:
    the boxes of the reversed dynamics, which are smooth); the correction always uses
    ``data``. ``training``: ``hidden``, ``iterations``, ``batch``, ``rate`` and the other
    options of :func:`ddma.methods.neural_network.fit_network`; ``rng`` is needed then."""
    if correction not in ("corner", "sum"):
        raise ValueError("correction must be 'corner' or 'sum'")
    n = len(data.shape)
    if network is None:
        if rng is None:
            raise ValueError("training needs rng (a numpy Generator)")
        lo, hi = data.feature_box()

        def targets(a, b):
            return np.hstack([0.5 * (a + b), 0.5 * (b - a)])

        network = fit_network(
            None, lo, hi, rng=rng,
            draw=_draw(data if train_data is None else train_data, targets),
            **_training(training),
        )  # fmt: skip
    net = _single(network)
    worst = np.zeros((2, n))
    size = np.zeros(n)
    absent = np.zeros(data.n_pairs, bool)
    for flat, q, p in data.chunks():
        has, lo, hi = data.boxes(q, p)
        absent[flat] = ~has
        if not has.any():
            continue
        lo, hi = lo[has], hi[has]
        y = net(data.features(q[has], p[has]))
        c, r = y[:, :n], y[:, n:]
        if correction == "corner":
            worst[0] = np.maximum(worst[0], np.maximum(hi - (c + r), (c - r) - lo).max(axis=0))
        else:
            worst[0] = np.maximum(worst[0], np.abs(0.5 * (lo + hi) - c).max(axis=0))
            worst[1] = np.maximum(worst[1], np.abs(0.5 * (hi - lo) - r).max(axis=0))
        size = np.maximum(size, np.maximum(np.abs(lo), np.abs(hi)).max(axis=0))
    # rounded up, with room for rounding of the network's value in a call of another size
    error = np.nextafter((worst.sum(axis=0) + 1e-9 * (1 + size)).astype(np.float32), np.inf)
    disabled = None
    if absent.any() and not isinstance(data, PredecessorBoxes):
        disabled = np.packbits(absent)
    return CornerStore(data, net, error.astype(float), disabled)


@dataclass(frozen=True, eq=False)
class IndexStore:
    """A network that scores, per axis, every index of the first and of the last cell, with
    a table for the pairs it gets wrong (Sec. 3.2). The first cell has the extra class
    "below the domain", the last "above" it: either makes the pair disabled. ``pairs``
    (sorted), ``first``, ``last``: the table (first -1 on axis 0: disabled)."""

    data: _Pairs
    network: NeuralNetwork
    pairs: np.ndarray
    first: np.ndarray
    last: np.ndarray

    def _read(self, q, p):
        """``(sure, first, last)`` from the scores: first in -1..K-1, last in 0..K."""
        return _read_scores(self.network(self.data.features(q, p)), self.data.shape)

    def pair_boxes(self, q, p):
        """``(enabled, first, last)`` of pairs (eqs. (16)-(17))."""
        q, p = np.asarray(q), np.asarray(p)
        _, f, g = self._read(q, p)
        if self.pairs.size:
            flat = q.astype(np.int64) * self.data.n_p + p
            at = np.minimum(np.searchsorted(self.pairs, flat), self.pairs.size - 1)
            hit = self.pairs[at] == flat
            f[hit], g[hit] = self.first[at[hit]], self.last[at[hit]]
        top = self.data.shape - 1
        ok = np.all((f >= 0) & (g <= top), axis=1)
        return ok, np.clip(f, 0, top), np.clip(g, 0, top)

    @property
    def error_rate(self) -> float:
        """Part of the pairs that are in the table (the source's soundness error, eq. (14))."""
        return self.pairs.size / self.data.n_pairs

    @property
    def n_bytes(self) -> int:
        """Memory: weights in single precision, and the table (pair number and 2n cell
        indices per entry, in the smallest integer types that hold them)."""
        a = np.min_scalar_type(max(1, self.data.n_pairs - 1)).itemsize
        b = np.min_scalar_type(-int(self.data.shape.max()) - 1).itemsize
        entry = a + 2 * len(self.data.shape) * b
        return 4 * self.network.n_parameters + self.pairs.size * entry


def _best(scores):
    """``(class, sure)``: the largest score of each row and whether it leads clearly."""
    k = scores.argmax(axis=1)
    if scores.shape[1] == 1:
        return k, np.ones(len(k), bool)
    top = np.partition(scores, scores.shape[1] - 2, axis=1)[:, -2:]
    return k, top[:, 1] - top[:, 0] > _LEAD * (1 + np.abs(scores).max(axis=1))


def _read_scores(scores, shape):
    f = np.zeros((len(scores), len(shape)), np.int64)
    g = np.zeros_like(f)
    sure = np.ones(len(scores), bool)
    at = 0
    for j, k in enumerate(shape):
        a, s = _best(scores[:, at : at + k + 1])
        b, t = _best(scores[:, at + k + 1 : at + 2 * k + 2])
        f[:, j], g[:, j] = a - 1, b
        sure &= s & t
        at += 2 * k + 2
    return sure, f, g


def _index_targets(data, q, p):
    """The first and last cell of each pair, with -1 / K where the box leaves the domain."""
    if isinstance(data, _IndexBoxes):
        ok, f, g = _true_cells(data, q, p)
        f, g = f.astype(np.int64), g.astype(np.int64)
        f[~ok] = -1
        return f, g
    has, lo, hi = data.boxes(q, p)
    _, f, g = data.cells_met(lo, hi)
    f, g = f.astype(np.int64), g.astype(np.int64)
    f[(lo < data.domain[0]) | ~has[:, None]] = -1
    return f, np.where(hi > data.domain[1], data.shape, g)


def _positions(data, lo, hi):
    """Where the lower and upper corner of each box lies on every axis, in cells from the
    first one: cell k covers ``[k, k + 1]`` (a cell's middle for boxes given by indices)."""
    out = []
    for x in (lo, hi):
        for j, e in enumerate(data.grid.edges):
            k = np.clip(np.searchsorted(e, x[:, j], side="right") - 1, 0, len(e) - 2)
            out.append(k + (x[:, j] - e[k]) / (e[k + 1] - e[k]))
    return np.stack(out, axis=1)


def _nearest_head(net, shape, widen):
    """Append a layer that turns positions into scores: class k at the middle ``c_k`` of its
    cell scores ``2 c_k y - c_k^2 = y^2 - (y - c_k)^2``, largest for the nearest middle, so
    the best class is the cell that holds the position [elementary]. Lower corners are moved
    down and upper corners up by ``widen`` first."""
    n, rows, off = len(shape), [], []
    for j, K in enumerate(shape):
        for col, c in ((j, np.arange(-1, K) + 0.5), (n + j, np.arange(K + 1) + 0.5)):
            c = c - 0.5 * K  # smaller numbers
            W = np.zeros((K + 1, 2 * n))
            W[:, col] = 2 * c
            rows.append(W)
            off.append(-(c**2) - K * c)
    H, h = np.concatenate(rows), np.concatenate(off)
    W, b = list(net.weights), list(net.biases)
    move = np.repeat([-widen, widen], n)
    W[-1], b[-1] = H @ W[-1], H @ (b[-1] + move) + h  # both layers are affine: fold them into one
    return NeuralNetwork(W, b, slope=net.slope, activation=net.activation)


def compress_indices(
    data, *, rng=None, network=None, head: str = "scores", widen: float = 0.01, **training
) -> IndexStore:
    """Alg. 2 of the source: train a network that names the first and last successor cell on
    each axis (one score per index, mean squared error against 0/1 targets, as in the
    authors' code), compare it with all pairs and keep a table of the pairs whose cells it
    does not cover (eqs. (13)-(15)).

    Two rules are added for pairs that leave the domain, which the source does not discuss:
    such a pair is right only if the network says so, and a pair whose best score does not
    lead clearly goes to the table.

    ``head``: ``"scores"`` (default) trains the scores as in the source. ``"nearest"``
    (ddma's choice, not in the source) trains the positions of the box corners, as
    :func:`compress_corners` does, and sets the last layer so that the best score belongs to
    the cell at that position; the check over all pairs is the same. ``widen`` (cells) then
    enlarges the box on every side before the cells are read: more extra transitions, fewer
    pairs in the table, and cells that a box only touches are found. Other arguments as in
    :func:`compress_corners`."""
    if head not in ("scores", "nearest"):
        raise ValueError("head must be 'scores' or 'nearest'")
    shape = data.shape
    offsets = np.concatenate([[0], np.cumsum(2 * shape + 2)])
    if network is None:
        if rng is None:
            raise ValueError("training needs rng (a numpy Generator)")
        lo, hi = data.feature_box()
        positions = _draw(data, lambda a, b: _positions(data, a, b))

        def draw(rng, k):
            if head == "nearest":  # pairs without a box have no position
                return positions(rng, k)
            q, p = np.divmod(rng.integers(data.n_pairs, size=k), data.n_p)
            f, g = _index_targets(data, q, p)
            Y = np.zeros((k, offsets[-1]))
            rows = np.arange(k)
            for j, K in enumerate(shape):
                Y[rows, offsets[j] + f[:, j] + 1] = 1
                Y[rows, offsets[j] + K + 1 + g[:, j]] = 1
            return data.features(q, p), Y

        network = fit_network(
            None, lo, hi, rng=rng, draw=draw, **{"scale": "common", **_training(training)}
        )
        if head == "nearest":
            network = _nearest_head(network, shape, float(widen))
    net = _single(network)
    if net.n_out != offsets[-1]:
        raise ValueError(f"the network needs {offsets[-1]} outputs")
    out = [], [], []
    for flat, q, p in data.chunks():
        sure, a, b = _read_scores(net(data.features(q, p)), shape)
        f, g = _index_targets(data, q, p)
        on = np.all((f >= 0) & (g < shape), axis=1)
        said = np.all((a >= 0) & (b < shape), axis=1)
        right = np.where(on, said & np.all((a <= f) & (b >= g), axis=1), ~said) & sure
        for part, values in zip(out, (flat, f, g)):
            part.append(values[~right])
    return IndexStore(data, net, *(np.concatenate(o) for o in out))


def mismatch_rate(data, store) -> float:
    """The source's mismatch rate (end of Sec. 3.1): transitions of the store that the
    abstraction does not have, divided by the transitions of the abstraction. Raises
    AssertionError when a transition is missing. A pair enabled in the abstraction and
    disabled in the store (its larger box leaves the domain) adds nothing. For predecessors
    the pairs without any are counted too: what the store answers there is extra."""
    extra = total = 0
    back = isinstance(data, PredecessorBoxes)
    for _, q, p in data.chunks():
        ok, f, g = _true_cells(data, q, p)
        k, a, b = store.pair_boxes(q, p)
        both = k & ok
        if (back and np.any(ok & ~k)) or (not back and np.any(k & ~ok)):
            raise AssertionError("the store enables other pairs than the abstraction")
        if np.any((a > f) & both[:, None]) or np.any((b < g) & both[:, None]):
            raise AssertionError("the store misses a transition of the abstraction")
        size = np.prod(g - f + 1, axis=1, dtype=np.int64)
        big = np.prod(np.maximum(b - a + 1, 0), axis=1, dtype=np.int64)
        total += int(size[ok].sum())
        extra += int(big[k].sum() - size[both].sum())
    return extra / max(1, total)


# -------------------------------------------------------------------------- abstraction
class CompressedAbstraction(GridAbstraction):
    """A grid abstraction read from a store: transitions are computed on demand
    (``lazy``), so :func:`ddma.safety` and :func:`ddma.reach_avoid` run on it with memory
    for the network and the winning set only. ``original``: the abstraction that was
    compressed. Its guarantee carries over with all its assumptions, because every pair
    that is enabled here is enabled there and has at least the same successors (R-0111);
    pairs can be lost, transitions of the remaining ones cannot. The store must have been made
    from the original (its grid, input points and domain are compared, its boxes are not).
    An original that reads states or relates them in its own way (measured states, frames,
    input cells) is refused."""

    lazy = True
    method_name = "ddma.network_compression"

    def __init__(self, store, original):
        for name in ("cell_of", "cells_inside", "wrap", "finite_system", "_record_relation"):
            if getattr(type(original), name) is not getattr(GridAbstraction, name):
                raise ValueError(f"{type(original).__name__} has its own {name}: not supported")
        if type(original).as_abstraction is not GridAbstraction.as_abstraction and not hasattr(
            original.U, "points"
        ):
            raise ValueError("the inputs must be points")
        d, dom = store.data, original.domain
        dom = (original.X.lo, original.X.hi) if dom is None else (dom.lo, dom.hi)
        if not (
            [len(e) for e in d.grid.edges] == [len(e) for e in original.X.edges]
            and all(np.array_equal(a, b) for a, b in zip(d.grid.edges, original.X.edges))
            and np.array_equal(d.points, original.U.points)
            and all(np.array_equal(a, b) for a, b in zip(d.domain, dom))
        ):
            raise ValueError("the store has another grid, other inputs or another domain")
        self.store = store
        g = original.guarantee
        self._guarantee = dataclasses.replace(
            g, sources=(*g.sources, SOURCE), note=f"stored by a network (R-0111); {g.note}"
        )
        self.X, self.U = original.X, original.U
        self._relation = original.relation
        self.assumption = original.assumption
        self.how = "network that stores a grid abstraction, compared with it at every pair"
        self.domain = original.domain
        self.input_set = original.input_set
        self.concrete = original.concrete
        self.time = original.time
        self.sampling = original.sampling
        self.enabled = self.first = self.last = None

    @property
    def guarantee(self):
        """The original's guarantee, with the source of the compression added."""
        return self._guarantee

    def pair_boxes(self, q, p):
        """``(enabled, first, last)`` of the pairs ``(q[i], p[i])``, from the network."""
        if not self.lazy:
            return super().pair_boxes(q, p)
        q, p = np.asarray(q), np.asarray(p)
        if q.size <= _CHUNK:
            return self.store.pair_boxes(q, p)
        parts = [
            self.store.pair_boxes(q[s : s + _CHUNK], p[s : s + _CHUNK])
            for s in range(0, q.size, _CHUNK)
        ]
        return tuple(np.concatenate(a) for a in zip(*parts))

    def successor_cells(self, q: int, p: int) -> np.ndarray:
        """Flat indices of the successor cells of ``(q, p)``, sorted."""
        from ..core.finite import as_finite

        if not self.lazy:
            return super().successor_cells(q, p)
        return as_finite(self).successors(q, p)

    def n_transitions(self) -> int:
        """Number of transitions (evaluates every pair)."""
        if not self.lazy:
            return super().n_transitions()
        total = 0
        for _, q, p in self.store.data.chunks():
            ok, f, g = self.store.pair_boxes(q, p)
            total += int(np.prod(g - f + 1, axis=1, dtype=np.int64)[ok].sum())
        return total

    def expand(self) -> CompressedAbstraction:
        """The same abstraction with its tables written out (fast to solve, large)."""
        d = self.store.data
        shape = (d.n_q, d.n_p, len(d.shape))
        ok = np.zeros(shape[:2], bool)
        f, g = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
        for _, q, p in d.chunks():
            ok[q, p], f[q, p], g[q, p] = self.store.pair_boxes(q, p)
        out = copy.copy(self)
        out.lazy = False
        out.enabled, out.first, out.last = ok, f, g
        return out

    def method_parameters(self) -> dict:
        """Grid, inputs, kind of store and size of the network."""
        return {
            "cells": [int(k) for k in self.X.shape],
            "n_inputs": int(self.n_inputs),
            "store": type(self.store).__name__,
            "hidden": [int(k) for k in self.store.network.hidden],
            "bytes": int(self.store.n_bytes),
        }


# ---------------------------------------------------------------------------- synthesis
def candidate_reach_avoid(abst, backward, target, avoid=None, *, keep_candidates: bool = True):
    """Reach-avoid synthesis with a store of the predecessors (Sec. 3.3, Alg. 3).

    Round i looks up the predecessors of the cells won in the last round (eq. (18)) and
    examines those pairs only (eqs. (19)-(20)). ``abst``: a :class:`CompressedAbstraction`;
    ``backward``: a store for its :class:`PredecessorBoxes`. Returns a
    :class:`ddma.Controller`.

    ``keep_candidates=False`` is Alg. 3 as printed: a cell that fails is examined again only
    if it is found again. It can miss winning cells: the network may add a transition to a
    cell that is won later, and nothing brings the first cell back then. True (default) looks
    up pairs instead of cells and keeps those that failed, which gives the cells of
    :func:`ddma.reach_avoid` on ``abst`` (R-0111 [elementary])."""
    from ..synthesis.controllers import Controller

    store = abst.store
    nq, npi = store.data.n_q, store.data.n_p
    if (backward.data.n_q, backward.data.n_p) != (nq, npi):
        raise ValueError("abst and backward must have the same cells and inputs")
    target = np.asarray(target, bool).reshape(-1)
    avoid = np.zeros(nq, bool) if avoid is None else np.asarray(avoid, bool).reshape(-1)
    if target.size != nq or avoid.size != nq:
        raise ValueError("target and avoid must have one entry per state cell")
    shape = tuple(int(s) for s in store.data.shape)
    won = target & ~avoid
    value = np.where(won, 0.0, np.inf)
    allowed = np.zeros((nq, npi), bool)
    pool = np.zeros((nq, npi), bool)
    new = np.flatnonzero(won)
    step = 0
    while new.size:
        step += 1
        # +1 at the first corner, -1 behind the last: the cumulative sum counts the boxes
        for p in range(npi):
            ok, f, g = backward.pair_boxes(new, np.full(new.size, p))
            ok &= np.all(f <= g, axis=1)  # a cell without predecessors may get an empty box
            f, g = f[ok], g[ok]
            mark = np.zeros([s + 1 for s in shape], np.int32)
            for corner in np.ndindex(*(2,) * len(shape)):
                at = tuple(np.where(c, g[:, j] + 1, f[:, j]) for j, c in enumerate(corner))
                np.add.at(mark, at, -1 if sum(corner) % 2 else 1)
            for j in range(len(shape)):
                np.cumsum(mark, axis=j, out=mark)
            pool[:, p] |= mark[tuple(slice(0, s) for s in shape)].reshape(-1) > 0
        if not keep_candidates:
            pool |= pool.any(axis=1)[:, None]  # eq. (18): cells, with all their inputs
        q, p = np.nonzero(pool & ~(won | avoid)[:, None])
        sat = _summed_area(shape, won)
        good = np.zeros(q.size, bool)
        for s in range(0, q.size, _CHUNK):
            a, b = q[s : s + _CHUNK], p[s : s + _CHUNK]
            ok, f, g = store.pair_boxes(a, b)
            good[s : s + _CHUNK] = ok & (_bad_in_boxes(sat, f, g) == 0)
        allowed[q[good], p[good]] = True
        new = np.unique(q[good])
        value[new] = step
        won[new] = True
        if not keep_candidates:
            pool[:] = False
    return Controller(abst, allowed, won, value)


# --------------------------------------------------------------------------- controller
@dataclass(frozen=True, eq=False)
class CompressedController:
    """A controller stored as a network and a table (Sec. 4, eq. (24)): at a cell of the
    winning set the network's best-scored input is allowed, or the cell is in the table.
    ``cells`` (sorted) and ``rows`` (packed bits of the allowed inputs): the table.
    ``domain``: packed bits of the winning set, or None: then the controller cannot tell
    that a state lies outside it and answers with some input there. ``stop``: packed bits of
    the cells where the original names no input (the target of a reach-avoid goal)."""

    original: object
    network: NeuralNetwork
    cells: np.ndarray
    rows: np.ndarray
    domain: np.ndarray | None
    n_defined: int

    @property
    def error_rate(self) -> float:
        """Part of the cells that are in the table (eq. (22))."""
        return self.cells.size / max(1, self.n_defined)

    @property
    def n_bytes(self) -> int:
        """Memory: weights in single precision, the table (cell number and one bit per
        input), and the winning set's bits when kept."""
        a = np.min_scalar_type(max(1, self.original.abstraction.n_states - 1)).itemsize
        d = 0 if self.domain is None else self.domain.size
        return 4 * self.network.n_parameters + self.cells.size * a + self.rows.size + d

    def inputs(self, q) -> np.ndarray:
        """The input number at each cell ``q``; -1 where the winning set is kept and does
        not give the cell an input."""
        q = np.atleast_1d(np.asarray(q, np.int64))
        grid = self.original.abstraction.X
        lo, hi = grid.cell_boxes(q)
        k = self.network(0.5 * (lo + hi)).argmax(axis=1)
        if self.cells.size:
            at = np.minimum(np.searchsorted(self.cells, q), self.cells.size - 1)
            hit = self.cells[at] == q
            k[hit] = np.unpackbits(self.rows[at[hit]], axis=1).argmax(axis=1)
        if self.domain is not None:
            k[(self.domain[q >> 3] >> (7 - (q & 7))) & 1 == 0] = -1
        return k

    def __call__(self, x):
        """The input for one state ``x``, or None outside the grid or the kept set."""
        from ..synthesis.controllers import _cells_of

        q = int(_cells_of(self.original.abstraction, x)[0])
        k = -1 if q < 0 else int(self.inputs(q)[0])
        if k < 0:
            return None
        lo, hi = self.original.abstraction.U.cell_boxes(np.array([k]))
        return 0.5 * (lo + hi)[0]


def compress_controller(
    controller, *, rng=None, network=None, keep_domain: bool = True, **training
) -> CompressedController:
    """Alg. 4 of the source: a network scores every input at a cell centre (0/1 targets, all
    allowed inputs count as right), its best input is checked at every cell of the winning
    set, and the cells where it is not allowed keep their allowed inputs in a table.

    ``controller``: a :class:`ddma.Controller` with its table of allowed inputs. Any choice
    among its allowed inputs must keep the goal, as for :func:`ddma.safety` and
    :func:`ddma.reach_avoid`; then the compressed controller wins from the same cells
    (Lemma 4.1). A controller that relies on progress facts is refused. Cells without an
    allowed input (the target) are left out. Other arguments as in
    :func:`compress_corners`."""
    if controller.allowed is None:
        raise ValueError("needs the controller's table of allowed inputs")
    if controller.progress:
        raise ValueError("a controller with progress facts may need more than any allowed input")
    allowed = np.asarray(controller.allowed, bool)
    grid = controller.abstraction.X
    cells = np.flatnonzero(np.asarray(controller.domain, bool) & allowed.any(axis=1))
    if not cells.size:
        raise ValueError("the controller allows no input anywhere")

    def centres(q):
        lo, hi = grid.cell_boxes(q)
        return 0.5 * (lo + hi)

    if network is None:
        if rng is None:
            raise ValueError("training needs rng (a numpy Generator)")

        def draw(rng, k):
            q = cells[rng.integers(cells.size, size=k)]
            return centres(q), allowed[q].astype(float)

        network = fit_network(
            None, grid.lo, grid.hi, rng=rng, draw=draw,
            **{"scale": "common", **_training(training)},
        )  # fmt: skip
    net = _single(network)
    if net.n_out != allowed.shape[1]:
        raise ValueError(f"the network needs {allowed.shape[1]} outputs")
    wrong = []
    for s in range(0, cells.size, _CHUNK):
        q = cells[s : s + _CHUNK]
        k, sure = _best(net(centres(q)))
        wrong.append(q[~(sure & allowed[q, k])])
    wrong = np.concatenate(wrong)
    domain = None
    if keep_domain:
        mask = np.zeros(allowed.shape[0], bool)
        mask[cells] = True
        domain = np.packbits(mask)
    return CompressedController(
        controller, net, wrong, np.packbits(allowed[wrong], axis=1), domain, int(cells.size)
    )
