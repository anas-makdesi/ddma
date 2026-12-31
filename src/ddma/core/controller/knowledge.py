"""Controllers that remember their past readings (core requirement 1, CR-6, step 2).

Step 1 (:mod:`ddma.core.controller.measurement`) gives controllers without memory: they act on the
cell of the current reading only, so a coordinate that is not measured may take any value at
every step. Here the controller keeps a **knowledge box**: a box of states that contains every
state consistent with all its readings and inputs so far. Two readings of a gap, one step
apart, tell the controller the speed that closed the gap; a later reading narrows the box
again.

**Construction** (theory register R-0076). The idea is the knowledge-based abstraction of
[majumdar2020abstraction] (Alg. 1, Prop. 4.1): its states are the sets of states consistent
with an observed history, and a controller of it, applied to the history's set, solves the
output-feedback problem (Cor. 3.4). Those sets are infinitely many for continuous states;
ddma keeps them as boxes of a *knowledge grid* on :math:`X` (index boxes, rounded outward), so
the abstraction is finite [elementary]:

- the abstract states are index boxes :math:`K` of the knowledge grid; :math:`\\gamma(K)` is
  the closed box they cover;
- start: the first reading's cell :math:`\\Omega_0` gives
  :math:`K_0 = \\mathrm{round}(\\hat Q^{-1}(\\Omega_0))`, the box of states that may be read
  in it (:mod:`ddma.core.controller.measurement`, R-0075), rounded outward to the knowledge grid;
- step under :math:`u` to the next reading cell :math:`\\Omega'`: split :math:`\\gamma(K)`
  into its knowledge cells :math:`c`, take a box :math:`B_c \\supseteq F(c, u)` from the
  oracle, keep the cells whose successors may be read in :math:`\\Omega'`
  (:math:`(B_c)_I + V` meets :math:`\\Omega'`), and set
  :math:`K' = \\mathrm{round}\\big(\\mathrm{hull}_{c\\ \\mathrm{kept}} B_c \\cap
  \\hat Q^{-1}(\\Omega')\\big)`. The split is what passes information from the readings to the
  unmeasured coordinates: a cell of leader speeds that cannot explain the new gap reading is
  dropped. :math:`\\Delta(K, u)` is the set of these :math:`K'` over the cells :math:`\\Omega'`
  that meet :math:`(\\mathrm{hull}_c B_c)_I + V`; the pair is disabled if some :math:`B_c`
  leaves :math:`X`;
- invariant: if :math:`x_k \\in \\gamma(K_k)` and the controller updates its box with the same
  rule from its actual input and the cell of its actual reading, then
  :math:`x_{k+1} \\in \\gamma(K_{k+1})` and :math:`K_{k+1} \\in \\Delta(K_k, u_k)`; so the
  controller's boxes form a run of the abstraction, and a safety or reach-avoid controller of
  the abstraction, with labels ":math:`\\gamma(K) \\subseteq A`", enforces the specification on
  the true state (R-0076 [elementary]).

Only the boxes reached from the start boxes are built (as KA does). The controller's memory is
one abstract state: the knowledge box index, updated each step from the reading cell (not the
exact reading, so that the update is the one the abstraction made).

Room left on purpose: the knowledge box is one family of over-approximations of the knowledge
set; unions of boxes, zonotopes, the window of the last :math:`l` readings (Moor and Raisch's
:math:`l`-complete abstractions, :mod:`ddma.core.relation.behaviours`) or KAM's partition refinement
([majumdar2020abstraction] Alg. 2) are other families with the same invariant, and belief
distributions are wave 6.

**Lost readings** (theory register R-0266). With a loss pattern (``losses`` of an
:class:`ddma.core.Observation`) an abstract state is a pair :math:`(K, j)` of a box and the
state of the pattern. When the next reading is lost, the box becomes
:math:`\\mathrm{round}(\\mathrm{hull}_c B_c)`: everything the oracle allows, not narrowed by a
reading. Late readings are a shift in time: :mod:`ddma.methods.late_readings`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.sets import boxes_inside
from ..guarantee.guarantees import REACHED_AND_KNOWN, Citation
from .measurement import bounded_sensor

__all__ = [
    "KnowledgeAbstraction",
    "KnowledgeController",
    "build_knowledge_abstraction",
    "KNOWLEDGE_SOURCES",
]

#: the sources of the construction
KNOWLEDGE_SOURCES = (
    Citation(
        "majumdar2020abstraction",
        "Alg. 1, Prop. 4.1, Cor. 3.4 (knowledge-based abstraction, output feedback)",
    ),
    Citation("reissig2017feedback", "Sec. VI-B (measurement map P2, quantizer)"),
)

#: the source of the loss pattern as part of the abstract state
LOSS_SOURCE = Citation(
    "yang2021missing", "Assumption 1, Sec. 4 (loss pattern as an automaton; exact readings there)"
)

#: floating-point tolerance when rounding a box to the knowledge grid, in units of the
#: largest grid coordinate: an endpoint within it of a grid line is put on that line. It is a
#: few units in the last place (rounding errors of the grid lines themselves), far below the
#: oracles' own outward margin (1e-12 relative); the invariant of R-0076 holds up to it
SNAP = 16 * np.finfo(float).eps

_MAX_IMAGES = 30_000_000


def _edges(lo, hi, cells, name):
    cells = np.broadcast_to(np.asarray(cells, int), (len(lo),))
    if np.any(cells < 1):
        raise ValueError(f"{name}: at least one cell per axis")
    return [np.linspace(a, b, int(c) + 1) for a, b, c in zip(lo, hi, cells)]


def _cover(lo, hi, edges):
    """Index range [a, b] of the cells that may hold a point of [lo, hi] under the half-open
    quantizer of the reading grid (a point on a face between two cells belongs to the cell
    above it, the top face of the grid to the last cell; :meth:`KnowledgeAbstraction.reading_cell`
    uses the same rule): from the cell of ``lo`` to the cell of ``hi``."""
    n = len(edges) - 1
    a = np.clip(np.searchsorted(edges, lo, "right") - 1, 0, n - 1)
    b = np.clip(np.searchsorted(edges, hi, "right") - 1, 0, n - 1)
    return a, b


def _round_out(lo, hi, edges):
    """Smallest index range [a, b] whose cells cover [lo, hi] (endpoints within SNAP of a line
    are put on it); a zero-width interval on a line goes to the cell above it."""
    n = len(edges) - 1
    tol = SNAP * (1.0 + np.abs(edges[[0, -1]]).max())
    a = np.clip(np.searchsorted(edges, lo + tol, "right") - 1, 0, n - 1)
    b = np.clip(np.searchsorted(edges, hi - tol, "left") - 1, 0, n - 1)
    return a, np.maximum(a, b)


def _unique_pairs(pair, t):
    """Sorted unique ``(pair, t)``, stored in int32 where the values fit (memory)."""
    o = np.lexsort((t, pair))
    pair, t = pair[o], t[o]
    keep = np.ones(pair.size, bool)
    keep[1:] = (pair[1:] != pair[:-1]) | (t[1:] != t[:-1])
    pair, t = pair[keep], t[keep]
    small = np.iinfo(np.int32).max
    if pair.size and pair[-1] <= small:
        pair = pair.astype(np.int32)
    if t.size and t.max() <= small:
        t = t.astype(np.int32)
    return pair, t


class KnowledgeAbstraction:
    """A finite abstraction whose states are knowledge boxes (:func:`build_knowledge_abstraction`).

    Attributes: ``seen`` (what the controller sees, :class:`ddma.core.Observation`; its parts
    are also ``measurement``, the sensor, and ``losses``, the loss pattern),
    ``state_box`` (the box :math:`X` of true states), ``inputs`` (the input points (p, m)),
    ``reading_edges`` (grid lines of the
    reading cells, per read axis), ``knowledge_edges`` (grid lines of the knowledge grid, per
    state axis), ``box_lo``/``box_hi`` (|Q|, n) the index boxes of the states,
    ``start`` (one entry per reading cell: the state the controller starts in when its first
    reading falls there, -1 when no state of :math:`X` can be read there),
    and ``loss_state`` (|Q|,) the pattern's state in each
    abstract state. Synthesis reads it through :meth:`finite_transitions`
    (:func:`ddma.safety`, :func:`ddma.reach_avoid`)."""

    method_name = "ddma.knowledge"
    successor_sets = "union"

    def __init__(
        self,
        seen,
        X,
        inputs,
        reading_edges,
        knowledge_edges,
        oracle,
        split=None,
    ):
        self.seen = seen
        self.measurement = measurement = seen.sensor_for(np.size(X.lo))
        self.state_box = X
        self.inputs = np.atleast_2d(np.asarray(inputs, float))
        self.reading_edges = reading_edges
        self.knowledge_edges = knowledge_edges
        self.losses = seen.losses
        self.oracle = oracle
        self.oracle_name = getattr(oracle, "name", "oracle")
        self.n = len(knowledge_edges)
        self.split = tuple(
            sorted(set(measurement.unmeasured if split is None else (int(j) for j in split)))
        )
        self._keep = [j for j in range(self.n) if j not in self.split]
        self._kshape = tuple(len(e) - 1 for e in knowledge_edges)
        self._rshape = tuple(len(e) - 1 for e in reading_edges)
        self._ids: dict = {}
        self._buf_lo = np.zeros((1024, self.n), np.int64)
        self._buf_hi = np.zeros((1024, self.n), np.int64)
        self._buf_loss = np.zeros(1024, np.int64)
        self._transitions = None

    @property
    def box_lo(self) -> np.ndarray:
        """(|Q|, n) lower knowledge-grid indices of the boxes."""
        return self._buf_lo[: len(self._ids)]

    @property
    def box_hi(self) -> np.ndarray:
        """(|Q|, n) upper knowledge-grid indices of the boxes (inclusive)."""
        return self._buf_hi[: len(self._ids)]

    @property
    def loss_state(self) -> np.ndarray:
        """(|Q|,) state of the loss pattern in each abstract state."""
        return self._buf_loss[: len(self._ids)]

    # ----------------------------------------------------------------- the finite system
    @property
    def n_states(self) -> int:
        """Number of knowledge boxes built."""
        return len(self._ids)

    @property
    def n_inputs(self) -> int:
        """Number of input points."""
        return int(self.inputs.shape[0])

    @property
    def enabled(self) -> np.ndarray:
        """(|Q|, |P|): the pair is enabled (no successor of the box may leave X)."""
        return self._transitions.enabled_mask

    def finite_transitions(self, successor_sets=None):
        """The :class:`ddma.core.ExplicitTransitions` of the knowledge boxes."""
        return self._transitions

    def boxes(self, states=None):
        """``(lo, hi)``: the closed boxes :math:`\\gamma(K)` of the given states (all by
        default), (k, n) each."""
        s = np.arange(self.n_states) if states is None else np.atleast_1d(states)
        lo = np.stack([self.knowledge_edges[j][self.box_lo[s, j]] for j in range(self.n)], 1)
        hi = np.stack([self.knowledge_edges[j][self.box_hi[s, j] + 1] for j in range(self.n)], 1)
        return lo, hi

    def inside(self, A, hi=None) -> np.ndarray:
        """Mask of the knowledge boxes contained in the set ``A`` of true states (label of a
        safe set or a target; any set :func:`ddma.core.box_tests` accepts, or the corners
        ``A, hi`` of a box)."""
        return self._tests(A, hi)[0]

    def meeting(self, A, hi=None) -> np.ndarray:
        """Mask of the knowledge boxes that meet ``A`` (avoid them for an obstacle)."""
        return self._tests(A, hi)[1]

    def _tests(self, A, hi):
        from ..geometry.sets import Box
        from ..goal.labels import box_tests

        if hi is not None:
            A = Box(np.asarray(A, float), np.asarray(hi, float))
        return box_tests(A, *self.boxes())

    def reading_cell(self, y) -> int:
        """Flat index of the reading cell of the reading ``y`` under the half-open quantizer
        (on a face between two cells, the cell above it; on the top face of the grid, the last
        cell); ValueError outside the reading grid. The abstraction's successor cells follow
        the same rule, so the quantizer is single-valued."""
        y = np.asarray(y, float).ravel()
        idx = []
        for j, e in enumerate(self.reading_edges):
            if not (e[0] <= y[j] <= e[-1]):
                raise ValueError("the reading lies outside the reading grid")
            idx.append(int(np.clip(np.searchsorted(e, y[j], "right") - 1, 0, len(e) - 2)))
        return int(np.ravel_multi_index(idx, self._rshape))

    def update(self, q: int, p: int, cell: int) -> int:
        """The next knowledge box: from state ``q`` under input index ``p`` when the next
        reading falls in the reading cell ``cell`` (the rule of the module docstring). Raises
        ValueError when that reading is impossible from ``q`` (no state of the box can produce
        it) or when the box is not one the abstraction built."""
        succ = self._step(self.box_lo[[q]], self.box_hi[[q]], p, keep_leaving=True)
        j = self.losses.arrived[self.loss_state[q]]
        for _s, c, lo, hi in zip(*succ):
            if c == cell:
                key = self._key(lo[None], hi[None], j)[0]
                t = self._ids.get(key)
                if t is None:
                    raise ValueError("this knowledge box was not built (its pair was disabled)")
                return t
        raise ValueError("no state of the knowledge box can produce a reading in this cell")

    def update_lost(self, q: int, p: int) -> int:
        """The next abstract state from ``q`` under input index ``p`` when the next reading is
        lost (module docstring). Raises ValueError when the loss pattern does not allow it or
        when the box is not one the abstraction built."""
        if self.losses.lost[self.loss_state[q]] < 0:
            raise ValueError(f"the loss pattern allows no loss now ({self.losses.name})")
        _, lo, hi, j = self._step_lost(np.array([q]), int(p), keep_leaving=True)
        t = self._ids.get(self._key(lo, hi, j)[0])
        if t is None:
            raise ValueError("this knowledge box was not built (its pair was disabled)")
        return t

    # ----------------------------------------------------------------------- building
    def _key(self, lo, hi, j=0):
        both = np.concatenate([lo, hi], 1)
        dims = self._kshape + self._kshape
        if self.losses.n_states > 1:
            both = np.concatenate([both, np.broadcast_to(j, (len(lo),))[:, None]], 1)
            dims += (self.losses.n_states,)
        if float(np.prod(np.asarray(dims, float))) < 2.0**62:
            return np.ravel_multi_index(tuple(both.T), dims).tolist()
        return [row.tobytes() for row in np.ascontiguousarray(both, np.int64)]

    def _consistent(self, cells):
        """(lo, hi, ok) of :math:`\\hat Q^{-1}(\\Omega)` for flat reading cells."""
        idx = np.unravel_index(np.asarray(cells), self._rshape)
        ylo = np.stack([e[i] for e, i in zip(self.reading_edges, idx)], 1)
        yhi = np.stack([e[i + 1] for e, i in zip(self.reading_edges, idx)], 1)
        return self.measurement.consistent_box(ylo, yhi, self.state_box)

    def _round(self, lo, hi):
        a = np.empty(lo.shape, np.int64)
        b = np.empty(lo.shape, np.int64)
        for j, e in enumerate(self.knowledge_edges):
            a[:, j], b[:, j] = _round_out(lo[:, j], hi[:, j], e)
        return a, b

    def _images(self):
        """Successor boxes of every knowledge cell under every input, (cells, p, n) each."""
        n_c = int(np.prod(self._kshape))
        if n_c * self.n_inputs > _MAX_IMAGES:
            raise ValueError(
                f"{n_c} knowledge cells x {self.n_inputs} inputs is too many images; use a "
                "coarser knowledge grid"
            )
        idx = np.unravel_index(np.arange(n_c), self._kshape)
        lo = np.stack([e[i] for e, i in zip(self.knowledge_edges, idx)], 1)
        hi = np.stack([e[i + 1] for e, i in zip(self.knowledge_edges, idx)], 1)
        ilo = np.empty((n_c, self.n_inputs, self.n))
        ihi = np.empty_like(ilo)
        for p, u in enumerate(self.inputs):
            a, b = self.oracle.box_image(lo, hi, np.broadcast_to(u, (n_c, len(u))))
            a, b = np.asarray(a, float), np.asarray(b, float)
            if a.ndim == 3:  # a union of boxes: one knowledge box has to contain them all
                a, b = a.min(axis=0), b.max(axis=0)
            ilo[:, p], ihi[:, p] = a, b
        Xlo, Xhi = np.asarray(self.state_box.lo, float), np.asarray(self.state_box.hi, float)
        self._leave = ~boxes_inside(ilo, ihi, Xlo, Xhi, getattr(self.oracle, "margin", 0.0))
        rlo, rhi = self.measurement.reading_box(ilo, ihi)
        ra = np.empty(rlo.shape, np.int64)
        rb = np.empty(rlo.shape, np.int64)
        for j, e in enumerate(self.reading_edges):
            ra[..., j], rb[..., j] = _cover(rlo[..., j], rhi[..., j], e)
            outside = (rhi[..., j] < e[0]) | (rlo[..., j] > e[-1])
            ra[..., j][outside] = np.iinfo(np.int64).max // 4  # empty range, neutral for min/max
            rb[..., j][outside] = -1
        self._ilo, self._ihi, self._ra, self._rb = ilo, ihi, ra, rb

    def _slices(self, lo, hi):
        """Knowledge cells of the boxes (k, n): flat ids (k, *M) and a validity mask, with M the
        largest span per axis."""
        span = hi - lo + 1
        M = tuple(int(v) for v in span.max(0))
        off = np.stack(np.unravel_index(np.arange(int(np.prod(M))), M), 1)  # (S, n)
        valid = np.all(off[None] < span[:, None], axis=2)
        cells = np.minimum(lo[:, None, :] + off[None], hi[:, None, :])
        flat = np.ravel_multi_index(tuple(np.moveaxis(cells, 2, 0)), self._kshape)
        k = lo.shape[0]
        return flat.reshape((k,) + M), valid.reshape((k,) + M)

    def _pieces(self, lo, hi, p):
        """The pieces a box is split into (its knowledge cells along the ``split`` axes, whole
        along the others): validity (k, S), leave (k,), successor boxes (k, S, n) as the hull of
        the cells' boxes [elementary], reading index ranges (k, S, n_y)."""
        flat, valid = self._slices(lo, hi)
        k = lo.shape[0]
        other = tuple(1 + j for j in range(self.n) if j not in self.split)
        big = np.iinfo(np.int64).max // 4
        v = valid[..., None]
        ilo = np.where(v, self._ilo[flat, p], np.inf).min(axis=other)
        ihi = np.where(v, self._ihi[flat, p], -np.inf).max(axis=other)
        ra = np.where(v, self._ra[flat, p], big).min(axis=other)
        rb = np.where(v, self._rb[flat, p], -1).max(axis=other)
        leave = (self._leave[flat, p] & valid).reshape(k, -1).any(1)
        valid = valid.any(axis=other) if other else valid
        S = int(np.prod(valid.shape[1:]))
        return (
            valid.reshape(k, S),
            leave,
            ilo.reshape(k, S, self.n),
            ihi.reshape(k, S, self.n),
            ra.reshape(k, S, -1),
            rb.reshape(k, S, -1),
        )

    def _step(self, lo, hi, p, keep_leaving=False):
        """Successors of the boxes ``[lo, hi]`` (k, n) under input ``p``: arrays
        ``(state_row, reading_cell, new_lo, new_hi)``; unless ``keep_leaving``, rows whose
        pair is disabled (a successor may leave X) give nothing."""
        k = lo.shape[0]
        valid, leave, ilo, ihi, ra, rb = self._pieces(lo, hi, p)
        rows = np.flatnonzero(~leave) if not keep_leaving else np.arange(k)
        out_s, out_c, out_lo, out_hi = [], [], [], []
        if rows.size == 0:
            e = np.zeros((0, self.n), np.int64)
            return np.zeros(0, np.int64), np.zeros(0, np.int64), e, e
        valid, ilo, ihi, ra, rb = valid[rows], ilo[rows], ihi[rows], ra[rows], rb[rows]
        c0, c1 = ra.min(1), rb.max(1)  # (k, n_y)
        has = np.all(c1 >= c0, axis=1)
        G = np.where(has[:, None], c1 - c0 + 1, 0)
        cnt = np.prod(G, axis=1)
        row_of = np.repeat(np.arange(len(rows)), cnt)
        local = np.arange(row_of.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cell = np.empty((row_of.size, G.shape[1]), np.int64)
        for j in range(G.shape[1] - 1, -1, -1):  # mixed radix, last axis fastest
            g = G[row_of, j]
            cell[:, j] = c0[row_of, j] + local % g
            local //= g
        S = valid.shape[1]
        step = max(1, 4_000_000 // max(1, S * self.n))
        for i0 in range(0, row_of.size, step):
            r, c = row_of[i0 : i0 + step], cell[i0 : i0 + step]
            surv = valid[r] & np.all((ra[r] <= c[:, None]) & (c[:, None] <= rb[r]), axis=2)
            ok = surv.any(1)
            r, c, surv = r[ok], c[ok], surv[ok]
            if r.size == 0:
                continue
            sv = surv[..., None]
            hlo = np.where(sv, ilo[r], np.inf).min(1)
            hhi = np.where(sv, ihi[r], -np.inf).max(1)
            flat_c = np.ravel_multi_index(tuple(c.T), self._rshape)
            clo, chi, cok = self._consistent(flat_c)
            nlo, nhi = np.maximum(hlo, clo), np.minimum(hhi, chi)
            good = cok & np.all(nlo <= nhi + SNAP * (1 + np.abs(nhi)), axis=1)
            nhi = np.maximum(nlo, nhi)
            if self._keep:  # axes not split: only what the reading says (fewer boxes)
                nlo[:, self._keep], nhi[:, self._keep] = clo[:, self._keep], chi[:, self._keep]
            r, flat_c, nlo, nhi = r[good], flat_c[good], nlo[good], nhi[good]
            a, b = self._round(nlo, nhi)
            out_s.append(rows[r])
            out_c.append(flat_c)
            out_lo.append(a)
            out_hi.append(b)
        if not out_s:
            e = np.zeros((0, self.n), np.int64)
            return np.zeros(0, np.int64), np.zeros(0, np.int64), e, e
        return (
            np.concatenate(out_s),
            np.concatenate(out_c),
            np.concatenate(out_lo),
            np.concatenate(out_hi),
        )

    def _step_lost(self, states, p, keep_leaving=False):
        """Successors of ``states`` under input ``p`` when the next reading is lost: arrays
        ``(row, new_lo, new_hi, new_loss_state)``, a row only where the pattern allows a loss
        and, unless ``keep_leaving``, the pair is enabled."""
        lost = np.asarray(self.losses.lost)[self.loss_state[states]]
        rows = np.flatnonzero(lost >= 0)
        lo, hi = self.box_lo[states[rows]], self.box_hi[states[rows]]
        if rows.size == 0:
            return rows, lo, hi, lost[rows]
        valid, leave, ilo, ihi, _, _ = self._pieces(lo, hi, p)
        nlo = np.where(valid[..., None], ilo, np.inf).min(1)
        nhi = np.where(valid[..., None], ihi, -np.inf).max(1)
        # the true state stays in X (a pair whose successors may leave it is disabled)
        Xlo, Xhi = np.asarray(self.state_box.lo, float), np.asarray(self.state_box.hi, float)
        a, b = self._round(np.clip(nlo, Xlo, Xhi), np.clip(nhi, Xlo, Xhi))
        ok = np.ones(rows.size, bool) if keep_leaving else ~leave
        return rows[ok], a[ok], b[ok], lost[rows][ok]

    def _intern(self, lo, hi, j=0):
        keys = self._key(lo, hi, j)
        j = np.broadcast_to(j, (len(lo),))
        as_bytes = bool(keys) and isinstance(keys[0], bytes)
        arr = np.asarray(keys, dtype=object if as_bytes else np.int64)
        uniq, first, inv = np.unique(arr, return_index=True, return_inverse=True)
        ids = self._ids
        n0 = len(ids)
        out = np.empty(len(uniq), np.int64)
        new = []
        for t, key in enumerate(uniq.tolist()):
            v = ids.get(key)
            if v is None:
                v = len(ids)
                ids[key] = v
                new.append(first[t])
            out[t] = v
        if new:
            n1 = len(ids)
            if n1 > self._buf_lo.shape[0]:
                cap = max(n1, 2 * self._buf_lo.shape[0])
                for name in ("_buf_lo", "_buf_hi"):
                    b = np.zeros((cap, self.n), np.int64)
                    b[:n0] = getattr(self, name)[:n0]
                    setattr(self, name, b)
                b = np.zeros(cap, np.int64)
                b[:n0] = self._buf_loss[:n0]
                self._buf_loss = b
            new = np.asarray(new)
            self._buf_lo[n0:n1] = lo[new]
            self._buf_hi[n0:n1] = hi[new]
            self._buf_loss[n0:n1] = j[new]
        return out[np.asarray(inv).ravel()]

    def _build(self, max_states: int, batch: int, verbose: bool, first_inputs=()):
        from ..finite_model.finite import ExplicitTransitions

        self._images()
        n_r = int(np.prod(self._rshape))
        clo, chi, cok = self._consistent(np.arange(n_r))
        self.start = np.full(n_r, -1, np.int64)
        r = np.flatnonzero(cok)
        a, b = self._round(clo[r], chi[r])
        self.start[r] = self._intern(a, b, self.losses.start)
        arrived = np.asarray(self.losses.arrived)
        st = np.unique(self.start[r])
        for p in first_inputs:  # boxes after a blind first input, even where it may leave X
            _, _, nlo, nhi = self._step(self.box_lo[st], self.box_hi[st], int(p), keep_leaving=True)
            _, llo, lhi, lj = self._step_lost(st, int(p), keep_leaving=True)
            self._intern(nlo, nhi, arrived[self.losses.start])
            self._intern(llo, lhi, lj)
        p_n = self.n_inputs
        # per batch: sorted unique (state * p_n + input, successor), int32 when it fits
        PAIR, T = [], []
        q = 0
        while q < self.n_states:
            if self.n_states > max_states:
                raise ValueError(
                    f"more than {max_states} knowledge boxes; use coarser grids or raise max_states"
                )
            end = min(q + batch, self.n_states)
            lo, hi, js = self.box_lo[q:end], self.box_hi[q:end], self.loss_state[q:end]
            bp, bt = [], []
            for p in range(p_n):
                s, _, nlo, nhi = self._step(lo, hi, p)
                if s.size:
                    bp.append((s + q) * p_n + p)
                    bt.append(self._intern(nlo, nhi, arrived[js[s]]))
                s, nlo, nhi, nj = self._step_lost(np.arange(q, end), p)
                if s.size:
                    bp.append((s + q) * p_n + p)
                    bt.append(self._intern(nlo, nhi, nj))
            if bp:
                pair, t = _unique_pairs(np.concatenate(bp), np.concatenate(bt))
                PAIR.append(pair)
                T.append(t)
            q = end
            if verbose:
                print(f"knowledge boxes: {q} expanded, {self.n_states} found", flush=True)
        n = self.n_states
        # batches cover increasing, disjoint ranges of states, so the concatenation is sorted
        pair = np.concatenate(PAIR) if PAIR else np.zeros(0, np.int64)
        T = np.concatenate(T).astype(np.int64) if T else np.zeros(0, np.int64)
        del PAIR
        lens = np.bincount(pair, minlength=n * p_n)
        del pair
        ptr = np.concatenate([[0], np.cumsum(lens)])
        self._transitions = ExplicitTransitions((lens > 0).reshape(n, p_n), ptr, T)

    # --------------------------------------------------------------------- guarantee
    @property
    def relation(self):
        """The relation: a feedback refinement from the system of reading histories
        ([majumdar2020abstraction] Def. 3.3, the external trace system) to the knowledge
        boxes, a history being related to the box the controller computes from it
        ([majumdar2020abstraction] Def. 3.1, for enabled pairs; R-0076). The source's sound
        abstraction is its form of a feedback refinement relation (its Remark 1), hence the
        kind. It has no witness on single states: a state alone does not say which box the
        controller holds."""
        from ..relation.relations import Relation

        return Relation("feedback_refinement", "concrete")

    @property
    def guarantee(self):
        """``RelationHolds`` for the knowledge abstraction: every run of the controller's
        knowledge boxes is a run of the abstraction and keeps the true state in the box
        (R-0076), given the oracle's assumption."""
        from ..guarantee.guarantees import Guarantee, RelationHolds

        assumption = self.oracle.assumption()
        return Guarantee(
            RelationHolds(self.relation),
            assumptions=(assumption,) if assumption is not None else (),
            sources=KNOWLEDGE_SOURCES + ((LOSS_SOURCE,) if self._lossy else ()),
            results=("R-0076",) + (("R-0266",) if self._lossy else ()),
            note=(
                "knowledge sets of majumdar2020abstraction over-approximated by boxes of a "
                "knowledge grid, rounded outward; successors split per knowledge cell; pairs "
                "whose successors may leave X are disabled [elementary, R-0076]; floating "
                f"point: endpoints within {SNAP:g} (relative) of a grid line are put on it"
            ),
        )

    @property
    def _lossy(self) -> bool:
        return self.seen.lossy

    def method_parameters(self) -> dict:
        """Grids, inputs, measurement, loss pattern and oracle (plain data)."""
        return {
            **({"losses": self.losses.to_dict()} if self._lossy else {}),
            "measurement": self.measurement.to_dict(),
            "reading_cells": list(self._rshape),
            "knowledge_cells": list(self._kshape),
            "inputs": self.inputs.tolist(),
            "oracle": self.oracle_name,
            "n_states": self.n_states,
        }


def build_knowledge_abstraction(
    oracle,
    seen,
    X,
    inputs,
    reading_cells,
    knowledge_cells,
    *,
    max_states: int = 5_000_000,
    batch: int = 4000,
    verbose: bool = False,
    first_inputs=(),
    split=None,
) -> KnowledgeAbstraction:
    """Finite abstraction on knowledge boxes (module docstring, R-0076).

    - ``oracle``: successor oracle on states (``box_image(lo, hi, u)`` contains every successor
      of the box under ``u`` and every disturbance; ``assumption()``); asked once per knowledge
      cell and input;
    - ``seen``: what the controller sees: a sensor whose readings have a hard limit
      (:class:`ddma.core.BoxMeasurement`), or an :class:`ddma.core.Observation` that also says
      which readings may get lost. With losses each abstract state is a box and a state of the
      loss pattern (R-0266). A delay belongs in :func:`ddma.methods.late_readings.late_safety`;
    - ``X``: the box of true states; pairs whose successors may leave it are disabled;
    - ``inputs``: input points (p, m);
    - ``reading_cells``: cells per read axis of the uniform grid on the reading space
      :math:`X_I + V`;
    - ``knowledge_cells``: cells per state axis of the uniform knowledge grid on ``X``. On a
      measured axis it may be as fine as the reading grid; on an unmeasured axis its cell size
      is the resolution with which the readings can pin that coordinate down;
    - ``max_states``: stop (ValueError) beyond this many knowledge boxes;
    - ``first_inputs``: input indices the controller may apply blind at the first step
      (:meth:`KnowledgeController.guaranteed`); the boxes they lead to are built too;
    - ``split``: the state axes along which a box is split into its knowledge cells before
      the step (default: the unmeasured axes; ``range(n)`` splits along all). Along the other
      axes the successor box of a piece is the hull of its cells' boxes. Splitting more axes
      keeps more information and costs more.

    Only boxes reached from the start boxes (one per reading cell) are built. Use the result
    with :func:`ddma.safety` / :func:`ddma.reach_avoid` and labels
    :meth:`KnowledgeAbstraction.inside`, then :class:`KnowledgeController`.
    """
    from ..geometry.sets import Box
    from .observation import Observation

    X = Box(np.asarray(X.lo, float), np.asarray(X.hi, float))
    seen = Observation.of(seen).without(
        "delay",
        method="a knowledge abstraction",
        instead="give the delay to ddma.methods.late_readings.late_safety",
    )
    R = bounded_sensor(seen, X, "a knowledge abstraction")[1]
    abst = KnowledgeAbstraction(
        seen,
        X,
        inputs,
        _edges(np.asarray(R.lo, float), np.asarray(R.hi, float), reading_cells, "reading_cells"),
        _edges(X.lo, X.hi, knowledge_cells, "knowledge_cells"),
        oracle,
        split,
    )
    abst._build(int(max_states), int(batch), verbose, tuple(first_inputs))
    return abst


@dataclass
class _Run:
    xs: np.ndarray
    ys: np.ndarray
    us: np.ndarray
    states: np.ndarray


class KnowledgeController:
    """The controller with memory: it keeps the index of its knowledge box, applies an input
    the abstract controller allows there, and after the next reading moves to the box
    :meth:`KnowledgeAbstraction.update` gives (R-0076).

    ``controller``: the abstract controller from :func:`ddma.safety` or
    :func:`ddma.reach_avoid` on a :class:`KnowledgeAbstraction` (without progress facts);
    ``target``: mask of knowledge boxes where a reach-avoid run stops (default for a
    reach-avoid controller: the boxes of value 0).
    """

    def __init__(self, controller, target=None):
        abst = controller.abstraction
        if not isinstance(abst, KnowledgeAbstraction):
            raise TypeError("the controller was not synthesized on a knowledge abstraction")
        if not hasattr(controller, "value"):
            raise TypeError(
                "only safety and reach-avoid controllers run on knowledge boxes so far (a "
                "generalized Büchi controller can be synthesized, but has extra memory)"
            )
        if tuple(getattr(controller, "progress", ()) or ()):
            raise ValueError("controllers that rest on progress facts are not supported yet")
        if target is None and controller.value is not None:
            target = np.asarray(controller.value) == 0
        self.controller = controller
        self.abstraction = abst
        self.target = None if target is None else np.asarray(target, bool).ravel()
        self.state = None
        self._first = False

    @property
    def seen(self):
        """What the controller sees (:class:`ddma.core.Observation`)."""
        return self.abstraction.seen

    @property
    def guarantee(self):
        """``SpecificationSatisfied`` for the loop in which the controller reads the
        measurement and keeps its knowledge box: the box invariant (R-0076) makes the boxes a
        run of the abstraction, and the fixed points (Tabuada 2009 Thm. 6.6 safety, Thm. 6.10
        reach) keep that run in the labelled boxes, whose every state lies in the set."""
        from ..guarantee.guarantees import Guarantee, SpecificationSatisfied

        spec = "safety" if self.controller.value is None else REACHED_AND_KNOWN
        game = (
            Citation("tabuada2009verification", "Thm. 6.6")
            if spec == "safety"
            else Citation("tabuada2009verification", "Thm. 6.10, avoid states removed")
        )
        return Guarantee(
            SpecificationSatisfied(spec),
            sources=(KNOWLEDGE_SOURCES[0], game),
            depends_on=(self.abstraction.guarantee,),
            results=("R-0076",) + (("R-0266",) if self.abstraction._lossy else ()),
            note=(
                "holds at the sampling instants for every true state whose first reading falls "
                "in a reading cell whose start box is winning, or, after a blind first input, "
                "for the states KnowledgeController.guaranteed accepts (the start state must "
                "lie in the safe set: pass it as safe), when the safe or target boxes were "
                "labelled with KnowledgeAbstraction.inside [elementary]; exact arithmetic up "
                "to the rounding tolerance SNAP"
            )
            + self.seen.caveat,
        )

    def start(self, y) -> int:
        """Take the first reading ``y``: the memory becomes its start box (returned)."""
        q = int(self.abstraction.start[self.abstraction.reading_cell(y)])
        if q < 0:
            raise ValueError("no state of X can be read in this reading's cell")
        self.state = q
        self._first = True
        return q

    def observe(self, p: int, y) -> int:
        """After input index ``p`` was applied, take the next reading ``y`` (None: the reading
        was lost, which the abstraction's loss pattern must allow). The pair must be
        enabled (its successors stay in X), except for a blind first input, whose successor
        the caller vouches for (:meth:`guaranteed`)."""
        if self.state is None:
            raise ValueError("call start() with the first reading first")
        a = self.abstraction
        if not self._first and not a.enabled[self.state, int(p)]:
            raise ValueError("this input is not enabled in the current knowledge box")
        if y is None:
            self.state = a.update_lost(self.state, int(p))
        else:
            self.state = a.update(self.state, int(p), a.reading_cell(y))
        self._first = False
        return self.state

    def in_domain(self) -> bool:
        """True when the current knowledge box is winning."""
        return self.state is not None and bool(self.controller.domain[self.state])

    def knows_reached(self) -> bool:
        """True when the current knowledge box is in the target (reach-avoid): then the state is
        in it, and the controller knows it. The state can be there without this being True."""
        return self.target is not None and bool(self.target[self.state])

    def choose(self, pick: str = "first", rng=None) -> int:
        """Index of an allowed input in the current knowledge box (``pick``: ``"first"`` or
        ``"random"``); ValueError outside the domain."""
        idx = self.controller.allowed_inputs(self.state)
        if len(idx) == 0:
            raise ValueError("the knowledge box is not in the controller's domain")
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            return int(idx[rng.integers(len(idx))])
        return int(idx[0])

    def closed_loop(self, x0, step, n_steps: int, rng=None, pick="first", first_input=None):
        """Simulate the loop: read, update the knowledge box, choose, step. With a loss pattern,
        each reading that may be lost is lost with probability 1/2 (a row of nan in ``ys``).

        ``step(x, u) -> x_next`` (one state, one input point); ``rng`` draws the reading
        errors; ``first_input``: an input index applied before the controller acts (the
        controller only takes the first reading then; see :meth:`guaranteed`). Stops early in
        the target. Returns an object with ``xs`` (T+1, n), ``ys``, ``us`` (input points) and
        ``states`` (the knowledge boxes)."""
        rng = np.random.default_rng() if rng is None else rng
        m = self.abstraction.measurement
        x = np.asarray(x0, float)
        xs, ys, us, qs = [x], [], [], []
        y = m.read(x[None], rng)[0]
        ys.append(y)
        qs.append(self.start(y))
        p = first_input
        for _ in range(int(n_steps)):
            if p is None:
                if self.knows_reached():
                    break
                p = self.choose(pick, rng)
            u = self.abstraction.inputs[p]
            us.append(u)
            x = np.asarray(step(x, u), float)
            xs.append(x)
            y = m.read(x[None], rng)[0]
            a = self.abstraction
            if a._lossy and a.losses.draw(a.loss_state[self.state], rng)[0]:
                ys.append(np.full_like(y, np.nan))
                qs.append(self.observe(p, None))
            else:
                ys.append(y)
                qs.append(self.observe(p, y))
            p = None
        return _Run(np.array(xs), np.array(ys), np.array(us), np.array(qs))

    def guaranteed(self, x, first_input=None, safe=None) -> np.ndarray:
        """Mask over the rows of ``x`` (k, n): true states from which the loop is guaranteed.

        Without ``first_input``: every reading cell the state may be read in has a winning
        start box. With ``first_input`` (an input index the controller applies blind, as the
        open-loop first sampling period of Khaled, Zhang, Zamani's observer method): the
        state's successors stay in X (oracle box of the single state), and every start box of
        its readings, updated by every reading cell its successors may be read in, is
        winning, also when the second reading is lost [elementary]. ``safe``: the set of the
        specification (a set :func:`ddma.core.box_tests` accepts); with a blind first input the
        start state itself must lie in it, which no box checks (default: ``X``; rows outside
        ``X`` are never guaranteed)."""
        a = self.abstraction
        m = a.measurement
        x = np.atleast_2d(np.asarray(x, float))
        W = self.controller.domain
        out = np.zeros(len(x), bool)
        Xlo, Xhi = np.asarray(a.state_box.lo, float), np.asarray(a.state_box.hi, float)
        for t, xt in enumerate(x):
            if np.any(xt < Xlo) or np.any(xt > Xhi):
                continue  # states outside X are never guaranteed
            starts = self._start_cells(xt)
            if starts is None:
                continue
            if first_input is None:
                out[t] = all(W[a.start[c]] for c in starts)
                continue
            if safe is not None:
                from ..goal.labels import box_tests

                if not box_tests(safe, xt[None], xt[None])[0][0]:
                    continue
            p = int(first_input)
            u = a.inputs[p][None]
            ylo, yhi = (np.asarray(v, float) for v in a.oracle.box_image(xt[None], xt[None], u))
            margin = getattr(a.oracle, "margin", 0.0)
            if not np.all(boxes_inside(ylo, yhi, a.state_box.lo, a.state_box.hi, margin)):
                continue
            nxt = self._cells_meeting(*m.reading_box(ylo, yhi))
            good = True
            for c in starts:
                q = int(a.start[c])
                s, cc, lo, hi = a._step(a.box_lo[[q]], a.box_hi[[q]], p, keep_leaving=True)
                j = a.losses.arrived[a.losses.start]
                ids = {int(c2): a._ids.get(k) for c2, k in zip(cc, a._key(lo, hi, j))}
                _, lo, hi, lj = a._step_lost(np.array([q]), p, keep_leaving=True)
                if len(lj):  # the second reading may be lost; an unbuilt box is not winning
                    t2 = a._ids.get(a._key(lo, hi, lj)[0])
                    if t2 is None or not W[t2]:
                        good = False
                        break
                for c2 in nxt:
                    t2 = ids.get(c2)
                    if t2 is None or not W[t2]:
                        good = False
                        break
                if not good:
                    break
            out[t] = good
        return out

    def _cells_meeting(self, lo, hi):
        a = self.abstraction
        lo, hi = np.ravel(lo), np.ravel(hi)
        rng = []
        for j, e in enumerate(a.reading_edges):
            if hi[j] < e[0] or lo[j] > e[-1]:
                return []
            i0, i1 = _cover(lo[j], hi[j], e)
            rng.append(np.arange(int(i0), int(i1) + 1, dtype=np.int64))
        grids = np.meshgrid(*rng, indexing="ij")
        return np.ravel_multi_index(tuple(g.ravel() for g in grids), a._rshape).tolist()

    def _start_cells(self, xt):
        a = self.abstraction
        cells = self._cells_meeting(*a.measurement.reading_box(xt[None], xt[None]))
        if not cells or any(a.start[c] < 0 for c in cells):
            return None
        return cells
