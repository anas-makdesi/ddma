"""Multi-layered abstraction-based controller synthesis [hsu2018multilayered], with the lazy
(on-demand) construction of [hsu2018lazy].

Several uniform grids of one box are used at once: layer :math:`l = 1, \\dots, L` (index
``k = l - 1``, finest first) has cell size :math:`\\eta_l = 2^{l-1}\\underline\\eta` and
sampling time :math:`\\tau_l = 2^{l-1}\\underline\\tau` ([hsu2018lazy], Sec. 2.3). Each layer
carries a growth-bound abstraction of its own sampled system ([reissig2017feedback],
Def. VIII.3), so each is related to the concrete system by a feedback refinement relation.
Synthesis runs the usual safety / reach-avoid fixed points layer by layer, saving the
winning cells to the finest layer and loading them back into the others with the
under-approximation map :math:`\\Gamma_{ll'}` (eq. (13) of the arXiv version; ddma's
:meth:`ddma.core.PartitionHierarchy.under`). The result is a set of single-layer controllers;
at run time a state uses one of the layers whose controller domain contains its cell and
holds the chosen input for that layer's sampling time.

ddma builds layer ``k`` from a *base* sampled system (period :math:`\\underline\\tau`) by
composing it :math:`2^k` times: the centre successor is iterated and the growth bound is
applied :math:`2^k` times. For the growth bound of [reissig2017feedback], Thm. VIII.5, the
composition equals the bound for :math:`2^k \\underline\\tau` (both are
:math:`e^{L t} r + \\int_0^t e^{Ls}\\bar w\\,ds`) [elementary]. Every intermediate box
must lie in the enabling box, so a growth bound valid there suffices [elementary]; with an
``avoid`` mask the intermediate boxes must also miss the avoid cells, so the
specification then holds at every base sampling instant, not only at the layer's
(a ddma extension; the source checks the specification at the instants of the chosen
layers only, footnote in Sec. 2.2).

Functions: :class:`MultiLayerAbstraction` (layers, built eagerly or on demand),
:func:`multilayer_safety` (Alg. 1, eager and lazy), :func:`multilayer_reach_avoid`
(Alg. 2 with Algs. 3-4, eager and lazy), :class:`MultiLayerController` (selection of the
layer, sample-and-hold inputs, :meth:`MultiLayerController.verify`).
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import Callable

import numpy as np

from ..core import Assumption, Citation, Guarantee, RelationHolds, SpecificationSatisfied
from ..core.multiresolution import PartitionHierarchy
from ..core.relations import CellInputs, CellMembership, Relation
from .grid_reach import sampled_scope
from .symbolic import FRR_SOURCE, _index_boxes

__all__ = [
    "MultiLayerAbstraction",
    "MultiLayerController",
    "held_input_system",
    "multilayer_reach_avoid",
    "multilayer_safety",
    "refine_multilayer",
    "ENDS_ONLY",
]

HSU_ML = "hsu2018multilayered"
HSU_LAZY = "hsu2018lazy"
LAYERS_SOURCE = Citation(HSU_LAZY, "Sec. 2.3 (multi-layered systems, eta_l and tau_l)")
SAFE_SOURCE = Citation(HSU_LAZY, "Alg. 1, Thms. 1 and 3 (EagerSafe, LazySafe)")
REACH_SOURCE = Citation(HSU_LAZY, "Algs. 2-4, Thms. 2 and 4 (EagerReach_m, LazyReach_m)")
SOUND_SOURCE = Citation(HSU_ML, "Cor. 1 (soundness of multi-layered ABCS)")
_MARGIN = 1e-9
#: what the record of :meth:`MultiLayerAbstraction.as_abstraction` assumes about its
#: inputs and does not check (review 2026-12-11, m7)
MATCHING_INPUTS = (
    "the step and growth_bound given to the abstraction belong to the base system passed to "
    "as_abstraction (same dynamics, disturbance set and period), the input points lie in "
    "its input set, and for a cell that overhangs the enabling box the growth bound also "
    "bounds |xi(x, u, w) - phi(tau, c, u)| for x in the cell and in the box, with c the "
    "cell's centre (possibly outside the box) where step is defined; none of this is checked"
)
_CHUNK = 1_000_000  # cell-input pairs per block
#: label of answers about the base system observed only at the end of each held input
#: (:meth:`MultiLayerController.answers`): they never count for the base system
ENDS_ONLY = "checked only at the end of each held input"


def _sat(mask: np.ndarray, shape) -> np.ndarray:
    """n-D summed-area table of a boolean mask (C-order flat) on a grid of ``shape``."""
    s = np.zeros(tuple(int(v) + 1 for v in shape), np.int64)
    s[tuple(slice(1, None) for _ in shape)] = mask.reshape(shape)
    for ax in range(len(shape)):
        np.cumsum(s, axis=ax, out=s)
    return s


def _box_count(sat: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Number of marked cells in each index box ``[first, last]`` (arrays (..., n))."""
    n = first.shape[-1]
    f = first.astype(np.intp)
    g = last.astype(np.intp) + 1
    out = np.zeros(first.shape[:-1], np.int64)
    for corner in itertools.product((0, 1), repeat=n):
        idx = tuple(np.where(c, g[..., j], f[..., j]) for j, c in enumerate(corner))
        out += (-1 if (n - sum(corner)) % 2 else 1) * sat[idx]
    return out


class MultiLayerAbstraction:
    """The layers :math:`\\hat S_l` of [hsu2018lazy] (Sec. 2.3), each a growth-bound
    abstraction ([reissig2017feedback], Def. VIII.3) of the system sampled with
    :math:`\\tau_l = 2^{l-1}\\underline\\tau`, built cell by cell on demand.

    - ``hierarchy``: a :meth:`ddma.core.PartitionHierarchy.dyadic` hierarchy (layer ``k``
      has cells :math:`2^k` times wider than layer 0 on every axis).
    - ``step(x, u, w)``: the base sampled system's unperturbed successor
      :math:`\\varphi(\\underline\\tau, x, u)` for batches (k, n), (k, m), (k, n_w), called
      with ``w = w_center`` (default: ``n_w`` zeros, ``n_w`` defaulting to the state
      dimension).
    - ``inputs``: the input points (p, m).
    - ``growth_bound(r, u) -> (n,)``: a growth bound of the base sampled system
      ([reissig2017feedback], Def. VIII.2), increasing in ``r``, valid on ``domain``
      (e.g. :class:`ddma.methods.symbolic.LipschitzGrowthBound`).
    - ``domain``: the enabling box, inside the hierarchy's box (default: that box); a
      pair is enabled only when all of its :math:`2^k` successor boxes lie in it. As in
      :func:`ddma.methods.symbolic.build_abstraction`, the starting cell itself is not checked: the
      growth bound must hold on the cells too (they may overhang ``domain``, e.g. a centred
      grid).
    - ``avoid``: optional layer-0 cell mask; then a pair of layer ``k > 0`` is also
      disabled when one of its intermediate boxes (after :math:`1, \\dots, 2^k - 1` base
      steps) meets an avoid cell (ddma extension: the specification holds at every base
      instant).
    - ``assumption``: what the growth bound rests on (default: ``growth_bound.assumption()``
      if it has one, else an uncertified one).

    Layer ``k`` stores, per cell, ``computed[k]``; per (cell, input) ``enabled[k]`` and the
    index box ``first[k]``, ``last[k]`` of its successor cells in layer ``k`` (closed cells,
    as :func:`ddma.methods.symbolic.build_abstraction`). :meth:`compute` fills cells;
    ``pairs_computed[k]`` counts the (cell, input) pairs evaluated.
    """

    def __init__(
        self,
        hierarchy: PartitionHierarchy,
        step: Callable,
        inputs,
        growth_bound: Callable,
        *,
        w_center=None,
        n_w: int | None = None,
        domain=None,
        avoid=None,
        assumption: Assumption | None = None,
    ):
        if hierarchy.scales is None or not hierarchy.nested:
            raise ValueError("needs a dyadic hierarchy (PartitionHierarchy.dyadic)")
        self.hierarchy = hierarchy
        self.layers = hierarchy.layers
        self.n_layers = hierarchy.n_layers
        self.step = step
        self.inputs = np.atleast_2d(np.asarray(inputs, float))
        self.growth_bound = growth_bound
        P0 = self.layers[0]
        self.n = P0.ndim
        if w_center is None:
            w_center = np.zeros(self.n if n_w is None else int(n_w))
        self.w_center = np.asarray(w_center, float)
        lo = np.asarray(P0.lo if domain is None else domain.lo, float)
        hi = np.asarray(P0.hi if domain is None else domain.hi, float)
        if np.any(lo < np.asarray(P0.lo) - 1e-12) or np.any(hi > np.asarray(P0.hi) + 1e-12):
            raise ValueError(
                "domain must lie in the hierarchy's box (successor boxes are clipped to it)"
            )
        self.domain_lo, self.domain_hi = lo, hi
        self.shapes = [np.asarray(P.shape, np.intp) for P in self.layers]
        self.avoid = None if avoid is None else np.asarray(avoid, bool).ravel()
        if self.avoid is not None and self.avoid.size != P0.n_cells:
            raise ValueError("avoid needs one entry per layer-0 cell")
        self._avoid_sat = None if self.avoid is None else _sat(self.avoid, self.shapes[0])
        if assumption is None:
            make = getattr(growth_bound, "assumption", None)
            assumption = (
                make()
                if callable(make)
                else Assumption(
                    name="growth_bound",
                    statement="growth_bound(r, u) bounds |xi(x, u, w) - phi(tau, c, u)| "
                    "componentwise for |x - c| <= r, x and c in the domain, every "
                    "disturbance (Def. VIII.2 of reissig2017feedback)",
                    certified=False,
                )
            )
        self.assumption = assumption
        n_p = self.inputs.shape[0]
        dt = np.int16 if max(int(s.max()) for s in self.shapes) < 32000 else np.int32
        self.computed = [np.zeros(P.n_cells, bool) for P in self.layers]
        self.enabled = [np.zeros((P.n_cells, n_p), bool) for P in self.layers]
        self.first = [np.zeros((P.n_cells, n_p, self.n), dt) for P in self.layers]
        self.last = [np.zeros((P.n_cells, n_p, self.n), dt) for P in self.layers]
        self.pairs_computed = [0] * self.n_layers
        self.time_abstraction = 0.0
        self._aux: dict[int, tuple] = {}
        # growth radii per layer and input: radii[k][p] is (2^k, n), after each base step
        self._radii = []
        for k in range(self.n_layers):
            w = (np.asarray(self.layers[k].hi) - np.asarray(self.layers[k].lo)) / self.shapes[k]
            r0 = w / 2 * (1 + _MARGIN)
            per_p = []
            for p in range(n_p):
                r, rs = r0, []
                for _ in range(2**k):
                    r = np.asarray(growth_bound(r, self.inputs[p]), float)
                    if r.shape != (self.n,) or np.any(~np.isfinite(r)) or np.any(r < 0):
                        raise ValueError("growth_bound must return n finite nonnegative radii")
                    rs.append(r)
                per_p.append(np.array(rs))
            self._radii.append(per_p)

    @property
    def n_inputs(self) -> int:
        """Number of input points."""
        return self.inputs.shape[0]

    def duration(self, k: int) -> int:
        """Base steps per transition of layer ``k`` (:math:`2^k`)."""
        return 2 ** int(k)

    def _grid(self, k):
        P = self.layers[k]
        lo = np.asarray(P.lo, float)
        widths = (np.asarray(P.hi, float) - lo) / self.shapes[k]
        return lo, widths

    def _flow(self, k: int, cells: np.ndarray, p: int, check: bool, steps: int | None = None):
        """Centre successors of ``cells`` of layer ``k`` under input ``p`` after ``steps``
        base steps (default :math:`2^k`); returns (centre, ok) where ``ok`` says that
        every intermediate box passed the checks (``check``: in the domain and, with
        ``avoid``, missing the avoid cells)."""
        lo, widths = self._grid(k)
        idx = np.array(np.unravel_index(cells, tuple(self.shapes[k]))).T
        c = lo + (idx + 0.5) * widths
        u = np.broadcast_to(self.inputs[p], (cells.size, self.inputs.shape[1]))
        w = np.broadcast_to(self.w_center, (cells.size, self.w_center.size))
        ok = np.ones(cells.size, bool)
        steps = self.duration(k) if steps is None else steps
        radii = self._radii[k][p] if steps == self.duration(k) else None
        r = None
        for j in range(steps):
            c = np.asarray(self.step(c, u, w), float)
            if j < steps - 1 and check:
                r = radii[j]
                blo, bhi = c - r, c + r
                ok &= np.all(blo >= self.domain_lo, axis=1) & np.all(bhi <= self.domain_hi, axis=1)
                if self._avoid_sat is not None:
                    lo0, w0 = self._grid(0)
                    _, f0, l0 = _index_boxes(
                        blo, bhi, lo0, w0, self.shapes[0], self.domain_lo, self.domain_hi
                    )
                    ok &= _box_count(self._avoid_sat, f0, l0) == 0
        return c, ok

    def compute(self, k: int, cells) -> int:
        """Compute the transitions of the not yet computed cells among ``cells`` (mask or
        indices) of layer ``k`` ([hsu2018lazy], Alg. 3); returns how many cells were new."""
        k = int(k)
        cells = np.asarray(cells)
        if cells.dtype == bool:
            cells = np.flatnonzero(cells.ravel() & ~self.computed[k])
        else:
            cells = np.unique(cells.astype(np.intp))
            cells = cells[~self.computed[k][cells]]
        if cells.size == 0:
            return 0
        t0 = time.perf_counter()
        lo, widths = self._grid(k)
        step = max(1, _CHUNK // self.n_inputs)
        for s in range(0, cells.size, step):
            q = cells[s : s + step]
            for p in range(self.n_inputs):
                c, ok = self._flow(k, q, p, check=True)
                r = self._radii[k][p][-1]
                en, f, g = _index_boxes(
                    c - r, c + r, lo, widths, self.shapes[k], self.domain_lo, self.domain_hi
                )
                self.enabled[k][q, p] = en & ok
                self.first[k][q, p] = f
                self.last[k][q, p] = g
        self.computed[k][cells] = True
        self.pairs_computed[k] += int(cells.size) * self.n_inputs
        self.time_abstraction += time.perf_counter() - t0
        return int(cells.size)

    def compute_all(self, masks=None) -> None:
        """Eager construction: compute every cell of every layer (or of ``masks[k]``)."""
        for k in range(self.n_layers):
            self.compute(k, np.ones(self.layers[k].n_cells, bool) if masks is None else masks[k])

    def cpre(self, k: int, W: np.ndarray, cand: np.ndarray):
        """Controllable predecessor ([hsu2018lazy], eq. (8)) restricted to the computed
        cells of the mask ``cand``: returns ``(won, inp)`` with ``won`` the cells of
        ``cand`` having an enabled input whose successor cells all lie in ``W`` (masks of
        layer ``k``) and ``inp`` the first such input (-1 elsewhere). A cell whose
        transitions are not computed is never won (sound for the lazy construction)."""
        q = np.flatnonzero(cand & self.computed[k])
        won = np.zeros(W.size, bool)
        inp = np.full(W.size, -1, np.int32)
        if q.size == 0:
            return won, inp
        sat = _sat(~W, self.shapes[k])
        step = max(1, _CHUNK // self.n_inputs)
        for s in range(0, q.size, step):
            r = q[s : s + step]
            good = self.enabled[k][r] & (_box_count(sat, self.first[k][r], self.last[k][r]) == 0)
            w = good.any(axis=1)
            won[r[w]] = True
            inp[r[w]] = np.argmax(good[w], axis=1)
        return won, inp

    def _aux_boxes(self, k: int):
        """Index boxes on the coarsest layer of the auxiliary abstraction
        :math:`\\hat A_l = \\hat S(\\Sigma, \\tau_l, \\eta_L)` ([hsu2018lazy], Sec. 3.3;
        not restricted to the safe set or the domain: boxes are clipped to the grid)."""
        if k not in self._aux:
            t0 = time.perf_counter()
            top = self.n_layers - 1
            cells = np.arange(self.layers[top].n_cells)
            lo, widths = self._grid(top)
            r0 = widths / 2 * (1 + _MARGIN)
            F = np.zeros((cells.size, self.n_inputs, self.n), np.intp)
            G = np.zeros_like(F)
            for p in range(self.n_inputs):
                c, _ = self._flow(top, cells, p, check=False, steps=self.duration(k))
                r = r0
                for _ in range(self.duration(k)):
                    r = np.asarray(self.growth_bound(r, self.inputs[p]), float)
                _, F[:, p], G[:, p] = _index_boxes(
                    c - r, c + r, lo, widths, self.shapes[top], -np.inf, np.inf
                )
            self._aux[k] = (F, G)
            self.time_abstraction += time.perf_counter() - t0
        return self._aux[k]

    def cooperative_pre(self, k: int, Y: np.ndarray) -> np.ndarray:
        """:math:`\\mathrm{Pre}^{\\exists}_l(\\Upsilon)` ([hsu2018lazy], eq. (16)): coarsest
        cells with some input whose auxiliary successor box (duration of layer ``k``)
        meets a cell of ``Y`` (mask of the coarsest layer)."""
        F, G = self._aux_boxes(k)
        sat = _sat(Y, self.shapes[-1])
        return (_box_count(sat, F, G) > 0).any(axis=1)

    # ---- maps between layer k and layer 0 (dyadic grids, C order)
    def down(self, k: int, mask: np.ndarray, to: int = 0) -> np.ndarray:
        """:math:`\\Gamma_{l'l}` to the finer layer ``to``: the cells of layer ``to`` inside
        the cells of ``mask`` (layer ``k``)."""
        f = 2 ** (int(k) - int(to))
        m = mask.reshape(tuple(self.shapes[k]))
        for ax in range(self.n):
            m = np.repeat(m, f, axis=ax)
        return m.ravel()

    def up(self, k: int, mask0: np.ndarray, under: bool = True) -> np.ndarray:
        """:math:`\\Gamma_{l1}` (``under``, eq. (13)) or :math:`\\bar\\Gamma_{l1}` (eq. (18))
        from layer 0 to layer ``k``: cells all (some) of whose layer-0 cells are in
        ``mask0``."""
        if k == 0:
            return mask0.copy()
        return self._up(k, 0, mask0, under)

    def _up(self, k, frm, mask, under):
        f = 2 ** (int(k) - int(frm))
        sk = self.shapes[k]
        m = mask.reshape(tuple(int(v) for x in sk for v in (x, f)))
        axes = tuple(range(1, 2 * self.n, 2))
        return (m.all(axis=axes) if under else m.any(axis=axes)).ravel()

    def as_abstraction(self, system):
        """The record of the layers: a family (tuple) of one :class:`ddma.core.Abstraction`
        per layer ``k``, finest first, from the system with its input held for :math:`2^k`
        base steps (:func:`held_input_system`) to layer ``k`` as a finite transition system,
        with the feedback refinement relation "x in the cell of layer k" and input points
        ([reissig2017feedback], Def. V.2, Thm. VIII.4; [hsu2018lazy], Sec. 2.3). The layers
        are not related to each other by one relation (different sampling times), so they
        stay a family; the multi-layered controller uses them together ([hsu2018multilayered],
        Cor. 1). Nothing is recomputed: a layer holds the transitions computed so far, and a
        cell not yet computed has no enabled input (disabling pairs keeps a feedback
        refinement, [reissig2017feedback] Sec. VII, remark after Prop. VII.1) [elementary].

        ``system``: the base discrete-time system (one step = :math:`\\underline\\tau`) on the
        enabling box ``domain``, whose input set contains the input points. Raises ValueError
        when its state space is not that box."""
        from ..core import Abstraction, Method
        from ..core.finite import IndexBoxTransitions
        from ..core.relations import InputPoints
        from ..core.systems import FiniteTransitionSystem

        X1 = system.state_space
        lo, hi = getattr(X1, "lo", None), getattr(X1, "hi", None)
        if lo is None or not (
            np.array_equal(lo, self.domain_lo) and np.array_equal(hi, self.domain_hi)
        ):
            raise ValueError(
                "the base system's state space must be the enabling box "
                f"[{self.domain_lo.tolist()}, {self.domain_hi.tolist()}]"
            )
        matching = Assumption("matching_inputs", MATCHING_INPUTS, certified=False)
        out = []
        for k in range(self.n_layers):
            d = self.duration(k)
            concrete = system if d == 1 else held_input_system(system, d)
            enabled = self.enabled[k] & self.computed[k][:, None]
            model = IndexBoxTransitions(self.shapes[k], enabled, self.first[k], self.last[k])
            abstract = FiniteTransitionSystem(model, time=concrete.time, name=f"T_layer{k}")
            rel = Relation(
                "feedback_refinement",
                "concrete",
                None,
                witness=CellMembership(self.layers[k]),
                interface=InputPoints(self.inputs),
            )
            g = Guarantee(
                RelationHolds(rel),
                (self.assumption, matching),
                sources=(FRR_SOURCE, LAYERS_SOURCE),
                results=("R-0047",) if k else (),
                note=(
                    f"layer {k}: the base system with its input held for {d} steps; "
                    + (
                        f"the base growth bound applied {d} times bounds the {d}-step "
                        "system (every intermediate box in the domain) (R-0047, step 1); "
                        if k
                        else ""
                    )
                    + "cells not yet computed have no enabled input; pairs leaving the "
                    "domain disabled (Def. V.2, Prop. VII.1) [elementary]"
                    + (
                        "; with the avoid mask, pairs whose intermediate boxes meet an avoid "
                        "cell are disabled too (only removes inputs)"
                        if self.avoid is not None and k
                        else ""
                    )
                ),
            )
            method = Method(
                "ddma.multilayer",
                (FRR_SOURCE, LAYERS_SOURCE),
                {"layer": k, "duration": d, "cells": [int(v) for v in self.shapes[k]]},
            )
            out.append(Abstraction(concrete, abstract, rel, (g,), method))
        return tuple(out)

    def family(self, system=None, safe=None):
        """The layers as a :class:`ddma.core.AbstractionFamily` (CR-8), **coarsest first**
        (the family's priority order: the source's quantizer prefers coarse layers). Member
        ``"layer{k}"`` has the cells of layer ``k``, holds its input for :math:`2^k` base
        steps (``steps``; its answers are about that held system,
        :func:`ddma.core.held_system`, so its yes counts for the base system and it never
        says no) and, with the base ``system`` given, the record of :meth:`as_abstraction`
        (its finite transitions, relation and guarantee) so that ``family.answers`` can
        solve each layer on its own. Without ``system`` the members carry only cells and
        steps (enough for :meth:`MultiLayerController.family_controller`).

        A layer ``k > 0`` checks the specification at its intermediate base steps only
        through the avoid mask. Its answers are about the held system
        (:func:`ddma.core.held_system`, counted as yes for the base system) only when
        ``safe`` (layer-0 cells of the safe set) is given and the avoid mask contains every
        layer-0 cell outside it; otherwise they are about :data:`ENDS_ONLY` and never count
        for the base system."""
        from ..core.answers import held_system
        from ..core.families import AbstractionFamily, FamilyMember

        recs = None if system is None else self.as_abstraction(system)
        every_step = (
            self.avoid is not None
            and safe is not None
            and bool(np.all(self.avoid[~_as_mask(safe, self.layers[0].n_cells)]))
        )
        period = getattr(getattr(system, "time", None), "period", None)
        members = []
        for k in range(self.n_layers - 1, -1, -1):
            d = self.duration(k)
            kw = {}
            if recs is not None:
                kw = dict(abstraction=recs[k], finite=recs[k].abstract.finite_transitions())
            members.append(
                FamilyMember(
                    f"layer{k}",
                    self.layers[k],
                    period=None if period is None else d * float(period),
                    steps=d,
                    system=held_system(d) if (d == 1 or every_step) else ENDS_ONLY,
                    parameters={"layer": k, "cells": [int(v) for v in self.shapes[k]]},
                    **kw,
                )
            )
        return AbstractionFamily(members)

    def guarantee(self) -> Guarantee:
        """Each layer is a feedback refinement of the system sampled with its period
        ([reissig2017feedback], Thm. VIII.4), given the growth bound."""
        from .. import FinitePointPartition

        P0 = self.layers[0]
        rel = Relation(
            "feedback_refinement",
            "concrete",
            None,
            witness=CellMembership(P0),
            interface=CellInputs(FinitePointPartition(self.inputs)),
        )
        # the caller's step, growth bound and input points must belong to the system the
        # relation is about; uncertified, so the guarantee is conditional (FP-1 m7, FP-6)
        matching = Assumption("matching_inputs", MATCHING_INPUTS, certified=False)
        return Guarantee(
            RelationHolds(rel),
            (self.assumption, matching),
            sources=(FRR_SOURCE, LAYERS_SOURCE),
            note="layer k: the base growth-bound abstraction composed 2^k times (centre "
            "successor iterated, growth bound applied 2^k times; every intermediate box in "
            "the domain), a growth bound of the 2^k-step system [elementary]; pairs leaving "
            "the domain disabled (Def. V.2, Prop. VII.1) [elementary]. The relation shown "
            "is layer 0's; layer k's is x in its cell",
        )


def held_input_system(system, steps: int):
    """The discrete-time ``system`` with its input held for ``steps`` steps: one step of the
    result is ``steps`` steps of ``system`` under the same input, with one disturbance per
    step (the result's disturbance is their concatenation, support the product of
    ``steps`` copies of the support box; ``n_w = steps * system.n_w``), the same state and
    input sets and, for a sampled system, the period multiplied by ``steps``. Successors
    after the last step only are those of the result; the intermediate states are not
    constrained (Reissig et al. 2017 sample the continuous-time system at
    :math:`\\tau_l = 2^{l-1}\\underline\\tau` in the same way, Def. VIII.1)
    [elementary]."""
    import dataclasses

    from ..core import Box, DiscreteTime, DiscreteTimeSystem, Uncertainty

    d = int(steps)
    if d < 1:
        raise ValueError("steps must be at least 1")
    if d == 1:
        return system
    n_w = int(getattr(system, "n_w", 0) or 0)
    base = system

    def f(x, u, w):
        x = np.asarray(x, float)
        for j in range(d):
            wj = w[:, j * n_w : (j + 1) * n_w] if n_w else np.zeros((x.shape[0], 0))
            x = np.asarray(base.step(x, u, wj), float)
        return x

    dist = getattr(system, "disturbance", None)
    sup = getattr(dist, "support", dist)
    W = None
    if n_w and sup is None:
        raise ValueError("the held system needs the disturbance support of the base system")
    if sup is not None:
        if not (hasattr(sup, "lo") and hasattr(sup, "hi")):
            raise ValueError("the held system needs a box disturbance support")
        W = Uncertainty(Box(np.tile(np.asarray(sup.lo, float), d),
                            np.tile(np.asarray(sup.hi, float), d)))  # fmt: skip
    t = getattr(system, "time", None)
    period = getattr(t, "period", None)
    time = DiscreteTime(
        None if period is None else d * float(period),
        sampled_from=getattr(t, "sampled_from", None),  # still a sample of the same flow
    )
    out = DiscreteTimeSystem(
        f,
        system.state_space,
        system.input_space,
        disturbance=W,
        n_w=d * n_w,
        initial=getattr(system, "initial", None),
        time=time,
        name=(getattr(system, "name", "") or "T_sys") + f"_held{d}",
    )
    if getattr(system, "output_map", None) is not None:
        out = dataclasses.replace(
            out, output_space=system.output_space, output_map=system.output_map
        )
    return out


class MultiLayerController:
    """A multi-layered controller ([hsu2018lazy], Sec. 2.3): per layer ``k`` a domain
    ``domains[k]`` (cells of layer ``k``) and an input index ``inputs[k]`` per cell (-1
    outside), with ``ranks[k]`` the order in which reach-avoid cells were won (call,
    step).

    At a state x in layer-0 cell c, the layers whose domain contains the cell of x are
    candidates; ``select`` picks one:

    - ``"coarsest"``: the coarsest candidate (the quantizer :math:`\\mathbf Q` of the
      source);
    - ``"rank"`` (default for reach-avoid): the candidate won first (smallest rank, then
      coarsest). Each step then reaches a cell won earlier or the target, so the closed loop
      reaches the target [elementary; new, not in the source].

    The input is held for :math:`2^k` base steps (:meth:`hold`). ``domain`` is the layer-0
    projection (cells covered by some layer's domain).
    """

    def __init__(self, abstraction, domains, inputs, ranks, spec, target=None, select="rank"):
        #: time domain of the base system (set by the caller, e.g. the recipe), for the
        #: guarantee's time scope
        self.time = None
        self.abstraction = abstraction
        self.domains, self.inputs, self.ranks = domains, inputs, ranks
        self.spec = spec
        self.target = target
        #: layer-0 cells of the safe set, when known (set by the synthesis functions)
        self.safe = None
        self.stats: dict = {}
        if select not in ("coarsest", "rank"):
            raise ValueError("select must be 'coarsest' or 'rank'")
        self.select = select
        A = abstraction
        P0 = A.layers[0]
        idx = np.array(np.unravel_index(np.arange(P0.n_cells), tuple(A.shapes[0])))
        best_k = np.full(P0.n_cells, -1, np.int16)
        best_r = np.full(P0.n_cells, np.inf)
        for k in range(A.n_layers - 1, -1, -1):  # coarsest first: ties go to coarser layers
            anc = np.ravel_multi_index(tuple(idx // 2**k), tuple(A.shapes[k]))
            has = domains[k][anc]
            r = ranks[k][anc].astype(float)
            better = has & (best_k < 0 if select == "coarsest" else r < best_r)
            best_k[better], best_r[better] = k, r[better]
        self.layer = best_k
        self.domain = best_k >= 0
        if target is not None:
            self.domain = self.domain | target

    def cell_entry(self, c: np.ndarray):
        """``(k, q, p)`` arrays of the selected layer, its cell and input for layer-0 cells
        ``c`` (k = -1 where none)."""
        A = self.abstraction
        k = self.layer[c].astype(np.intp)
        idx = np.array(np.unravel_index(c, tuple(A.shapes[0]))).T
        q = np.full(c.size, -1, np.intp)
        p = np.full(c.size, -1, np.intp)
        for kk in np.unique(k[k >= 0]):
            s = k == kk
            q[s] = np.ravel_multi_index(tuple((idx[s] // 2**kk).T), tuple(A.shapes[kk]))
            p[s] = self.inputs[kk][q[s]]
        return k, q, p

    def hold(self, x):
        """``(u, n_steps)`` at one state x: the selected input point and the number of base
        steps to hold it; ``(None, 0)`` outside the domain (or in the target with no
        layer)."""
        A = self.abstraction
        x = np.asarray(x, float).reshape(1, -1)
        P0 = A.layers[0]
        if not bool(np.asarray(P0.contains(x)).ravel()[0]):
            return None, 0
        c = np.ravel_multi_index(tuple(P0.locate(x).T), tuple(A.shapes[0]))
        k, _, p = self.cell_entry(np.asarray(c).ravel())
        if k[0] < 0:
            return None, 0
        return A.inputs[p[0]].copy(), A.duration(k[0])

    def __call__(self, x):
        """The input at x (to be held for :meth:`hold`'s number of base steps)."""
        return self.hold(x)[0]

    def verify(self) -> bool:
        """Check the controller on the abstraction, on layer-0 cells: every selected pair is
        enabled and, for safety, its successor cells lie in the domain; for reach-avoid,
        iterating "successors in the verified set" from the target covers the domain (no
        cycles). True when the check passes [elementary: each layer is a feedback
        refinement, and the selected layer depends only on the layer-0 cell]."""
        A = self.abstraction
        c = np.flatnonzero(self.layer >= 0)
        k, q, p = self.cell_entry(c)
        n = A.n
        en = np.zeros(c.size, bool)
        f0 = np.zeros((c.size, n), np.intp)
        l0 = np.zeros((c.size, n), np.intp)
        for kk in np.unique(k):
            s = k == kk
            en[s] = A.computed[kk][q[s]] & A.enabled[kk][q[s], p[s]]
            f0[s] = A.first[kk][q[s], p[s]].astype(np.intp) * 2**kk
            l0[s] = (A.last[kk][q[s], p[s]].astype(np.intp) + 1) * 2**kk - 1
        if not en.all():
            return False
        if self.spec == "safety":
            sat = _sat(~self.domain, A.shapes[0])
            return bool(np.all(_box_count(sat, f0, l0) == 0))
        good = np.zeros(self.domain.size, bool) if self.target is None else self.target.copy()
        todo = np.ones(c.size, bool) & ~good[c]
        while todo.any():
            sat = _sat(~good, A.shapes[0])
            ok = todo & (_box_count(sat, f0, l0) == 0)
            if not ok.any():
                break
            good[c[ok]] = True
            todo &= ~ok
        return bool(np.all(good[self.domain]))

    def answers(self, name: str = "multilayer"):
        """The result as answers (:class:`ddma.core.Answers`, CR-8 families): **yes** on the
        layer-0 cells of :attr:`domain`, with :attr:`guarantee`; undecided elsewhere (the
        layers are feedback refinements, so a lost cell may be won on a finer grid: this
        method never answers no).

        Which system they are about (:attr:`ddma.core.AnswerPiece.system`): the base
        system (``""``) only when the specification is checked at every base step, i.e.
        the abstraction has an avoid mask that contains every layer-0 cell outside the safe
        set (intermediate boxes miss it); otherwise :data:`ENDS_ONLY`, the base system
        observed only at the end of each held input, whose answers never count for the
        base system (a yes there can coexist with a proven no for the base system checked
        at every step: on :math:`x^+ = -x` a layer holding its input for 2 steps keeps
        :math:`x = 1` in :math:`[0.5, 2]`, the base system cannot) [elementary]. Refused
        when :meth:`verify` fails or the guarantee is not established (``select="coarsest"``
        for reach-avoid, literature erratum 89)."""
        from ..core.answers import YES, AnswerPiece, Answers

        g = self.guarantee
        if g.status == "new_unproven" or not self.verify():
            raise ValueError(
                "this controller's guarantee is not established (the abstract closed loop "
                "fails the check; for the coarsest-layer choice see literature erratum 89): "
                "no yes answers; use select='rank'"
            )
        system = "" if self.every_step else ENDS_ONLY
        piece = AnswerPiece(self.abstraction.layers[0], self.domain, YES, g, name, system)
        return Answers(self.spec, (piece,), system)

    @property
    def every_step(self) -> bool:
        """Whether the specification is checked at every base step: the abstraction's
        avoid mask contains every layer-0 cell outside the safe set (:attr:`safe`, set by
        :func:`multilayer_safety` and :func:`multilayer_reach_avoid`)."""
        A = self.abstraction
        if A.avoid is None or self.safe is None:
            return False
        return bool(np.all(A.avoid[~np.asarray(self.safe, bool)]))

    def family_controller(self):
        """This controller as a :class:`ddma.core.FamilyController` over
        :meth:`MultiLayerAbstraction.family` (coarsest first), giving the same input and
        holding time at every state (tested):

        - safety (``select="coarsest"``): switching ``"any"``, the first (coarsest) layer
          whose domain holds the state's cell;
        - reach-avoid with ``select="rank"``: switching ``"rank"``, the layer whose cell was
          won first (ties: coarsest), with this controller's guarantee as the joint
          guarantee (R-0047: each step reaches a cell won earlier) [elementary].

        The layers' controllers are not correct on their own (a layer keeps the state in the
        union of the layers' domains, not in its own), so the joint guarantee
        (:attr:`guarantee`, [hsu2018multilayered] Cor. 1, [hsu2018lazy] Thms. 1-4) replaces
        theirs. Refused for reach-avoid with ``select="coarsest"`` (erratum 89)."""
        from ..core.answers import held_system
        from ..core.families import FamilyController

        if self.spec == "safety":
            switching = "any"
        elif self.select == "rank":
            switching = "rank"
        else:
            raise ValueError(
                "the coarsest-layer choice is not proven for reach-avoid (literature "
                "erratum 89); build the controller with select='rank'"
            )
        A = self.abstraction
        ctrls = {f"layer{k}": _LayerController(self, k) for k in range(A.n_layers)}
        fam = A.family()
        # the controller is about the base system whatever the members' answer labels
        fam = type(fam)(dataclasses.replace(m, system=held_system(m.steps)) for m in fam)
        return FamilyController(fam, ctrls, self.spec, switching, guarantee=self.guarantee)

    def winning_fraction(self) -> float:
        """Share of layer-0 cells in the domain."""
        return float(self.domain.mean())

    def layer_shares(self) -> list[float]:
        """Share of the domain's layer-0 cells handled by each layer (finest first)."""
        d = self.layer[self.layer >= 0]
        return [float(np.mean(d == k)) if d.size else 0.0 for k in range(len(self.domains))]

    @property
    def guarantee(self) -> Guarantee:
        """The closed loop of the multi-layered sample-and-hold controller satisfies the
        specification from every state of the domain ([hsu2018multilayered], Cor. 1;
        [hsu2018lazy], Thms. 1-4), given the layers' feedback refinement relations."""
        sources = (SOUND_SOURCE, SAFE_SOURCE if self.spec == "safety" else REACH_SOURCE)
        note = (
            "the specification is checked only at the end of each chosen layer's held "
            "input (a subset of the base steps)"
            if self.abstraction.avoid is None
            else "intermediate boxes miss the avoid cells, so the specification holds at "
            "every base step (ddma extension) [elementary]"
        )
        status = None
        if self.spec != "safety" and self.select == "coarsest" and not self.verify():
            status = "new_unproven"
            note += (
                "; the abstract closed loop with the coarsest choice FAILS the cycle check "
                "(literature erratum 89): the claim is not established"
            )
        if self.spec != "safety":
            note += (
                "; layer selection: smallest rank (each step reaches a cell won earlier) "
                "[elementary]"
                if self.select == "rank"
                else "; layer selection: coarsest (the source's quantizer)"
            )
        return Guarantee(
            SpecificationSatisfied(self.spec),
            sources=sources,
            depends_on=(self.abstraction.guarantee(),),
            note=note,
            status=status,
            results=("R-0047",),
            time_scope=self._time_scope(),
        )

    def _time_scope(self):
        """The scope of the guarantee: the base sampling instants with the avoid mask
        (every intermediate box is checked); without it only the instants that end a chosen
        layer's held input, which the run picks, so no single period is stated."""
        s = sampled_scope(self.time)
        if s is None or self.abstraction.avoid is not None:
            return s
        return dataclasses.replace(
            s,
            period=None,
            note="only at the end of each chosen layer's held input: multiples of "
            f"2^k tau (tau = {s.period:g}), a subset of the base instants",
        )


class _LayerController:
    """Layer ``k`` of a :class:`MultiLayerController`, as a member controller of a
    :class:`ddma.core.FamilyController`: ``domain`` (cells of layer ``k``), the input at a
    state (``__call__``), ``rank(x)`` (when the cell was won) and ``input_cells(x)`` (the
    layer-``k`` cell of ``x``, found through its layer-0 cell as the multi-layered
    controller does, if it is in the domain). It has no guarantee of its own (see
    :meth:`MultiLayerController.family_controller`)."""

    def __init__(self, ctrl: MultiLayerController, k: int):
        self.ctrl, self.k = ctrl, int(k)
        self.domain = np.asarray(ctrl.domains[self.k], bool)

    def _cell(self, x):
        A = self.ctrl.abstraction
        x = np.asarray(x, float).reshape(1, -1)
        P0 = A.layers[0]
        if not bool(np.asarray(P0.contains(x)).ravel()[0]):
            return -1
        idx = P0.locate(x)[0]
        q = int(np.ravel_multi_index(tuple(idx // 2**self.k), tuple(A.shapes[self.k])))
        return q if self.domain[q] else -1

    def input_cells(self, x) -> np.ndarray:
        """The layer cell of ``x`` (one entry) if it is in the domain, else empty."""
        q = self._cell(x)
        return np.array([q] if q >= 0 else [], dtype=np.intp)

    def rank(self, x) -> float:
        """When the cell of ``x`` was won (inf outside the domain)."""
        q = self._cell(x)
        return float(self.ctrl.ranks[self.k][q]) if q >= 0 else np.inf

    def __call__(self, x):
        q = self._cell(x)
        if q < 0:
            return None
        A = self.ctrl.abstraction
        return A.inputs[self.ctrl.inputs[self.k][q]].copy()


def refine_multilayer(grid, n_layers: int, build: Callable, specification: str, masks: Callable,
                      *, m: int = 2, lazy: bool = True, max_rounds: int = 3,
                      max_cells: int | None = None, max_seconds: float | None = None):  # fmt: skip
    """The refine step of the CR-8 families (:func:`ddma.core.refine_until_decided`) with
    the multi-layered method: synthesise on the hierarchy whose finest layer is ``grid`` (a
    uniform :class:`ddma.RectangularPartition`; ``n_layers`` layers,
    :meth:`ddma.core.PartitionHierarchy.dyadic`), then halve every cell of the finest layer
    (the layers must stay uniform and nested, so the whole grid is cut, keeping the base
    period) and synthesise again, keeping every round's yes answers.

    ``build(hierarchy) -> MultiLayerAbstraction`` builds the layers (step, inputs, growth
    bound, domain, avoid mask for that hierarchy); ``masks(grid) -> dict`` gives ``safe``
    (and ``target`` for ``"reach_avoid"``) on the cells of the finest layer. The method
    answers only yes, so the loop ends on a budget (``max_rounds``, ``max_cells``,
    ``max_seconds``) unless every cell is won. ``results`` of the returned
    :class:`ddma.core.RefinementRun` hold each round's :class:`MultiLayerController`. The
    rounds' answers combine only if every round is about the same base system: ``build``
    must use the same ``step`` and ``growth_bound`` (equal objects; bound methods of one
    object compare equal), inputs, disturbance centre and
    enabling box in every round (checked; ValueError otherwise) [elementary]. That the
    given step, growth bound and inputs belong to that system is the record's unchecked
    assumption ``matching_inputs``, as for a single run."""
    from ..core.families import refine_until_decided
    from ..core.rectangular import RectangularPartition

    if specification not in ("safety", "reach_avoid"):
        raise ValueError("specification must be 'safety' or 'reach_avoid'")

    first = {}

    def solve(P):
        eta = (np.asarray(P.hi, float) - np.asarray(P.lo, float)) / np.asarray(P.shape, float)
        h = PartitionHierarchy.dyadic(P.lo, P.hi, eta, n_layers)
        A = build(h)
        same = (A.step, A.growth_bound, A.inputs, A.w_center, A.domain_lo, A.domain_hi)
        if not first:
            first["v"] = same
        elif not (
            same[0] == first["v"][0]  # == so that bound methods of one object match
            and same[1] == first["v"][1]
            and all(np.array_equal(a, b) for a, b in zip(same[2:], first["v"][2:]))
        ):
            raise ValueError(
                "build must use the same step, growth bound, inputs, disturbance centre and "
                "enabling box in every round (the rounds' answers must be about one system)"
            )
        mk = masks(h.layers[0])
        if specification == "safety":
            ctrl = multilayer_safety(A, mk["safe"], lazy=lazy)
        else:
            ctrl = multilayer_reach_avoid(A, mk["target"], mk["safe"], m=m, lazy=lazy)
        name = f"multilayer {'x'.join(map(str, A.shapes[0]))}"
        return ctrl.answers(name), ctrl

    def split(P, undecided):
        return RectangularPartition.uniform(P.lo, P.hi, 2 * np.asarray(P.shape))

    return refine_until_decided(grid, solve, split=split, max_rounds=max_rounds,
                                max_cells=max_cells, max_seconds=max_seconds)  # fmt: skip


def _as_mask(m, n):
    m = np.asarray(m, bool).ravel()
    if m.size != n:
        raise ValueError(f"mask needs {n} entries (layer-0 cells), got {m.size}")
    return m


def multilayer_safety(
    abst: MultiLayerAbstraction, safe, lazy: bool = True, max_iter: int = 1_000_000
) -> MultiLayerController:
    """Multi-layered safety synthesis ([hsu2018lazy], Alg. 1): ``EagerSafe`` (``lazy`` False:
    every layer computed on its safe cells first) or ``LazySafe`` (transitions of layer
    ``l`` computed only on the frontier :math:`\\Gamma_{l1}(\\Psi) \\setminus
    \\Gamma_{l1}(\\Upsilon)`).

    ``safe``: layer-0 cells inside the safe set. Each outer iteration runs one step of the
    safety fixed point on every layer, coarsest first, saving the winning cells to layer 0;
    it stops when layer 0's set is unchanged. Sound and complete w.r.t. layer 0
    ([hsu2018lazy], Thms. 1, 3): the domain contains the single-layer safety domain of
    layer 0. It can be larger (coarser layers check the safe set only at the end of their
    held inputs, literature erratum 88), so "equal" holds only with one layer.
    """
    t0 = time.perf_counter()
    A = abst
    L = A.n_layers
    safe = _as_mask(safe, A.layers[0].n_cells)
    if not lazy:
        A.compute_all([A.up(k, safe) for k in range(L)])
    psi = safe.copy()
    for it in range(1, max_iter + 1):  # noqa: B007 (it is reported after the loop)
        aux = np.zeros_like(psi)
        doms, inps = [None] * L, [None] * L
        for k in range(L - 1, -1, -1):
            psi_k = A.up(k, psi)
            if lazy:
                A.compute(k, psi_k & ~A.up(k, aux))
            won, inp = A.cpre(k, psi_k, psi_k)
            doms[k], inps[k] = won, inp
            aux |= A.down(k, won)
        if np.array_equal(aux, psi):
            break
        psi = aux
    else:
        raise RuntimeError("multi-layered safety did not converge")
    ranks = [np.where(d, 0, np.inf) for d in doms]
    ctrl = MultiLayerController(A, doms, inps, ranks, "safety", select="coarsest")
    ctrl.safe = safe
    ctrl.stats = dict(
        iterations=it,
        time_total=time.perf_counter() - t0,
        time_abstraction=A.time_abstraction,
        pairs_computed=list(A.pairs_computed),
    )
    return ctrl


def multilayer_reach_avoid(
    abst: MultiLayerAbstraction,
    target,
    safe,
    m: int = 2,
    lazy: bool = True,
    select: str = "rank",
    max_calls: int = 1_000_000,
) -> MultiLayerController:
    """Multi-layered reach-avoid synthesis ([hsu2018lazy], Alg. 2): ``EagerReach_m``
    (``lazy`` False) or ``LazyReach_m`` (Algs. 3-4: transitions of layer ``l < L`` computed
    only for the cells under :math:`\\mathrm{Pre}^{\\exists, m}_l` of the current winning
    set, found on auxiliary abstractions of the coarsest grid).

    ``target``, ``safe``: layer-0 cell masks (cells inside the target / the safe set).
    The coarsest layer runs the reach fixed point to convergence, the others ``m`` steps at
    a time; a layer that reaches its fixed point hands over to the next finer one, one that
    does not to the next coarser one; the search stops at a fixed point of layer 0. Sound
    and complete w.r.t. layer 0 ([hsu2018lazy], Thms. 2, 4).
    """
    t0 = time.perf_counter()
    A = abst
    L = A.n_layers
    n0 = A.layers[0].n_cells
    safe = _as_mask(safe, n0)
    target = _as_mask(target, n0) & safe
    if m < 1:
        raise ValueError("m must be a positive integer")
    if not lazy:
        A.compute_all([A.up(k, safe) for k in range(L)])
    else:
        A.compute(L - 1, A.up(L - 1, safe))
    aux = target.copy()
    doms = [np.zeros(P.n_cells, bool) for P in A.layers]
    inps = [np.full(P.n_cells, -1, np.int32) for P in A.layers]
    ranks = [np.full(P.n_cells, np.inf) for P in A.layers]
    calls = 0
    k = L - 1
    explored = 0

    def reach(k, steps):
        nonlocal calls
        calls += 1
        T_k, R_k = A.up(k, aux), A.up(k, safe)
        W = T_k.copy()
        i = 0
        while steps is None or i < steps:
            i += 1
            won, inp = A.cpre(k, W, R_k & ~W)
            if not won.any():
                return W, True
            doms[k][won], inps[k][won] = True, inp[won]
            ranks[k][won] = calls * 2.0**32 + i  # exact in float64 (calls < 2^21)
            W |= won
        return W, False

    while calls < max_calls:
        if k == L - 1:
            W, _ = reach(k, None)
            aux |= A.down(k, W)
            if L == 1:
                break
            k -= 1
            continue
        if lazy:  # Alg. 4 (Explore_m)
            top = L - 1
            Y = A.up(top, aux, under=False)
            J = A.cooperative_pre(k, Y)
            for _ in range(m - 1):
                J = J | A.cooperative_pre(k, J)
            Wp = J & ~A.up(top, aux)
            explored += A.compute(k, A.down(top, Wp, to=k) & A.up(k, safe))
        W, fixed = reach(k, m)
        aux |= A.down(k, W)
        if fixed:
            if k == 0:
                break
            k -= 1
        else:
            k += 1
    else:
        raise RuntimeError("multi-layered reach-avoid did not converge")
    ctrl = MultiLayerController(A, doms, inps, ranks, "reach_avoid", target=target, select=select)
    ctrl.safe = safe
    ctrl.stats = dict(
        calls=calls,
        time_total=time.perf_counter() - t0,
        time_abstraction=A.time_abstraction,
        pairs_computed=list(A.pairs_computed),
    )
    return ctrl
