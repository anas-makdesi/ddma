"""Finite abstractions of mixed-monotone discrete-time systems (Coogan and Arcak 2015).

The concrete system is

.. math:: x^+ = F(x, u, w), \\qquad w \\in W = \\bigcup_{l=1}^{L} [\\underline w^l, \\overline w^l],

with a finite set of inputs (the modes :math:`m \\in M` of the source's switched system (3)).
It is *mixed monotone* if it has a *decomposition function* :math:`d(x, w, \\hat x, \\hat w)`
(per input) with :math:`d(x, w, x, w) = F(x, w)`, nondecreasing in :math:`(x, w)` and
nonincreasing in :math:`(\\hat x, \\hat w)` ([coogan2015efficient], Defs. 2-3; ddma
writes :math:`d` for the source's :math:`f`, :math:`w` for its :math:`d` and :math:`u`
for its mode :math:`m`). Then, for a box of states and a box of disturbances
([coogan2015efficient], Thm. 1, eq. (27)),

.. math:: F([\\underline x, \\overline x], [\\underline w, \\overline w])
   \\subseteq [d(\\underline x, \\underline w, \\overline x, \\overline w),
              d(\\overline x, \\overline w, \\underline x, \\underline w)]:

two evaluations of :math:`d` per cell, input and disturbance box, whatever the dimension.
The abstraction has a transition from cell :math:`q` under :math:`u` to every cell that
meets one of these boxes (Thm. 2, eq. (34); Algorithm 1 with the gridded successor search
of Algorithm 3), and "x lies in the cell" is a feedback refinement relation from the
concrete system to it (Thm. 2 gives the transition condition (33); with Def. V.2 of
[reissig2017feedback] this is a feedback refinement [elementary]).

- :class:`DecompositionFunction`: a given decomposition function and the disturbance boxes;
  :meth:`~DecompositionFunction.box_image` is Thm. 1.
- :func:`sign_stable_decomposition`: the decomposition function of Prop. 1 (eqs. (9)-(11))
  for a system whose partial derivatives have constant signs on X x W; the bounds it gives
  are tight (Prop. 2).
- :func:`signs_from_jacobian_bounds`: the sign pattern from Jacobian bounds.
- :func:`build_mixed_monotone_abstraction`: the abstraction (Thm. 2) on a uniform grid, as a
  :class:`ddma.methods.symbolic.GridAbstraction` that :func:`ddma.safety` and
  :func:`ddma.reach_avoid` accept.
- :func:`is_stuttering` / :func:`stuttering_cells`: Algorithm 4 (self-loops no trajectory
  can follow for ever).

Relation to Anas Makdesi's monotone methods in ddma: a monotone system is mixed monotone
with :math:`d(x, w, \\hat x, \\hat w) = F(x, w)` (Corollary 1, the image of a box lies between
the images of its corners), the bound behind :class:`ddma.PartitionedSimulatingMap` and
:func:`ddma.monotone_envelope`; :func:`ddma.embedding_envelope` and the bounded-derivative
models use Jacobian bounds of any sign, which this source does not cover (only constant
signs, Prop. 1). See docs/methods/coogan2015.md.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..core import Assumption, Citation, Guarantee, SpecificationSatisfied
from ..core.geometry.sets import widen
from ..synthesis.controllers import Controller, safety

__all__ = [
    "DecompositionFunction",
    "MixedMonotoneSafetyController",
    "safety_controller",
    "build_mixed_monotone_abstraction",
    "is_stuttering",
    "sign_stable_decomposition",
    "signs_from_jacobian_bounds",
    "stuttering_cells",
]

COOGAN = "coogan2015efficient"
DEF_SOURCE = Citation(COOGAN, "Defs. 2-3 (decomposition function)")
PROP1_SOURCE = Citation(COOGAN, "Prop. 1, eqs. (9)-(11) (sign-stable Jacobians)")
THM1_SOURCE = Citation(COOGAN, "Thm. 1, eq. (27) (box image from two evaluations)")
THM2_SOURCE = Citation(COOGAN, "Thm. 2, eqs. (33)-(34); Algorithms 1 and 3")
FRR_DEF = Citation("reissig2017feedback", "Def. V.2 (feedback refinement relation)")
ALG4_SOURCE = Citation(COOGAN, "Sec. 4.3, Algorithm 4 (stuttering self-loops)")
SAFETY_SOURCE = Citation("tabuada2009verification", "Thm. 6.6 (maximal fixed point)")
REFINE_SOURCE = Citation("reissig2017feedback", "Thm. VI.3 (refined controller C o Q)")

# relative outward margin on the box image (rounding in the evaluations of d)
_MARGIN = 1e-12


def _boxes(W, n_w: int):
    """The disturbance set as a list of (lo, hi) pairs of length-n_w arrays."""
    if W is None:
        return [(np.zeros(n_w), np.zeros(n_w))]
    if hasattr(W, "lo") and hasattr(W, "hi"):
        W = [W]
    out = []
    for B in W:
        lo, hi = (B.lo, B.hi) if hasattr(B, "lo") else B
        lo, hi = np.asarray(lo, float).ravel(), np.asarray(hi, float).ravel()
        if lo.shape != hi.shape or (n_w is not None and lo.size != n_w):
            raise ValueError(f"each disturbance box needs {n_w} lower and upper bounds")
        if np.any(lo > hi) or np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
            raise ValueError("disturbance boxes need lo <= hi")
        out.append((lo, hi))
    if not out:
        raise ValueError("W must contain at least one box")
    return out


def _rows(a, k: int, m: int) -> np.ndarray:
    """``a`` as k rows of length m (one row is repeated)."""
    if m == 0:
        return np.zeros((k, 0))
    return np.broadcast_to(np.asarray(a, float).reshape(-1, m), (k, m))


class DecompositionFunction:
    """A decomposition function :math:`d(x, w, \\hat x, \\hat w, u)` of
    :math:`x^+ = F(x, u, w)` ([coogan2015efficient], Defs. 2-3) and the disturbance set.

    - ``d(x, w, x_hat, w_hat, u) -> (k, n)``: batches ``x``, ``x_hat`` (k, n), ``w``,
      ``w_hat`` (k, n_w), ``u`` (k, m). For every input point it must satisfy C1
      :math:`d(x, w, x, w, u) = F(x, u, w)`, C2 nondecreasing in :math:`(x, w)` and C3
      nonincreasing in :math:`(\\hat x, \\hat w)`, on X x W, for the componentwise order
      (other orthant orders: flip coordinates first).
    - ``n_w``: disturbance dimension (0: none). ``W``: the disturbance set, a box
      (anything with ``lo``, ``hi``), a list of boxes or ``(lo, hi)`` pairs (their union,
      eq. (32)), or ``None`` (no disturbance).
    - ``origin``: where ``d`` comes from; ``certified``: whether ``d`` is known to be a
      decomposition function (the guarantee is conditional otherwise); ``source``: the
      citation of the construction of ``d`` (default: Defs. 2-3).
    """

    #: relative margin against rounding on every box (:func:`ddma.core.geometry.sets.widen`)
    margin = _MARGIN

    def __init__(
        self,
        d: Callable,
        n_w: int = 0,
        W=None,
        origin: str = "",
        certified: bool = True,
        source: Citation | None = None,
    ):
        self.d = d
        self.n_w = int(n_w)
        self.W = _boxes(W, self.n_w) if (W is not None or self.n_w == 0) else None
        if self.W is None:
            raise ValueError("W is required when n_w > 0")
        self.origin = origin
        self.certified = bool(certified)
        self.source = source or DEF_SOURCE

    @property
    def n_boxes(self) -> int:
        """Number L of disturbance boxes."""
        return len(self.W)

    def __call__(self, x, w, x_hat, w_hat, u=None) -> np.ndarray:
        """:math:`d(x, w, \\hat x, \\hat w, u)` for batches (rows)."""
        x = np.atleast_2d(np.asarray(x, float))
        k = x.shape[0]
        u = np.zeros((k, 0)) if u is None else np.atleast_2d(np.asarray(u, float))
        w, w_hat = _rows(w, k, self.n_w), _rows(w_hat, k, self.n_w)
        x_hat = np.atleast_2d(np.asarray(x_hat, float))
        out = np.asarray(self.d(x, w, x_hat, w_hat, u), float)
        if out.shape != x.shape:
            raise ValueError(f"d must return shape {x.shape}, got {out.shape}")
        return out

    def box_image(self, lo, hi, u=None):
        """``(ylo, yhi)``: boxes that contain :math:`F([lo, hi], u, W)`, one per disturbance
        box ([coogan2015efficient], Thm. 1, eq. (27)):
        :math:`[d(lo, \\underline w, hi, \\overline w), d(hi, \\overline w, lo, \\underline w)]`,
        widened by a relative 1e-12 against rounding. Shapes (k, n) for one disturbance box,
        (L, k, n) for L > 1; ``lo``, ``hi`` (k, n), ``u`` (k, m) or ``None``."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        if lo.shape != hi.shape or np.any(lo > hi):
            raise ValueError("lo and hi must have the same shape with lo <= hi")
        ylo, yhi = [], []
        for w_lo, w_hi in self.W:
            a = self(lo, w_lo, hi, w_hi, u)
            b = self(hi, w_hi, lo, w_lo, u)
            if np.any(a > b + 1e-9 * (1 + np.abs(b))):
                raise ValueError(
                    "d(lo, w_lo, hi, w_hi) exceeds d(hi, w_hi, lo, w_lo): d is not a "
                    "decomposition function (C2/C3 fail) on this box"
                )
            a, b = np.minimum(a, b), np.maximum(a, b)
            a, b = widen(a, b, self.margin)
            ylo.append(a)
            yhi.append(b)
        if len(ylo) == 1:
            return ylo[0], yhi[0]
        return np.stack(ylo), np.stack(yhi)

    def assumption(self) -> Assumption:
        """That ``d`` is a decomposition function on X x W (Def. 2), as an
        :class:`ddma.core.Assumption`."""
        return Assumption(
            name="decomposition_function",
            statement="d(x, w, x, w, u) = F(x, u, w); d nondecreasing in (x, w) and "
            "nonincreasing in (x_hat, w_hat) for the componentwise order, on X x W, for "
            "every input point (Def. 2, C1-C3)"
            + (f"; d from: {self.origin}" if self.origin else ""),
            origin="given",
            parameters={"n_w": self.n_w, "n_disturbance_boxes": self.n_boxes},
            certified=self.certified,
            source=self.source,
        )


def signs_from_jacobian_bounds(J_lo, J_hi) -> np.ndarray:
    """Sign pattern (+1, -1 or 0 per entry) of a Jacobian known to lie in
    ``[J_lo, J_hi]`` elementwise: +1 where ``J_lo >= 0`` (0 where both bounds are 0), -1
    where ``J_hi <= 0``. Raises ``ValueError`` when an entry can take both signs (the
    system is then not sign-stable in the sense of [coogan2015efficient], Prop. 1)."""
    J_lo = np.asarray(J_lo, float)
    J_hi = np.asarray(J_hi, float)
    if J_lo.shape != J_hi.shape or np.any(J_lo > J_hi):
        raise ValueError("J_lo and J_hi must have the same shape with J_lo <= J_hi")
    s = np.where(J_lo >= 0, 1, np.where(J_hi <= 0, -1, 2))
    s[(J_lo == 0) & (J_hi == 0)] = 0
    if np.any(s == 2):
        i, j = np.argwhere(s == 2)[0]
        raise ValueError(
            f"entry ({i}, {j}) of the Jacobian can take both signs "
            f"([{J_lo[i, j]}, {J_hi[i, j]}]): not sign-stable (Prop. 1)"
        )
    return s.astype(int)


def _sign_matrix(s, n_out: int, n_in: int, name: str) -> np.ndarray:
    s = np.asarray(s, float).reshape(n_out, n_in) if n_in else np.zeros((n_out, 0))
    if not np.all(np.isin(s, (-1, 0, 1))):
        raise ValueError(f"{name} entries must be -1, 0 or +1")
    return s


def sign_stable_decomposition(
    F: Callable,
    x_signs,
    w_signs=None,
    W=None,
    origin: str = "",
    certified: bool = True,
) -> DecompositionFunction:
    """The decomposition function of [coogan2015efficient], Prop. 1 (eqs. (9)-(11)), for
    the componentwise order.

    - ``F(x, u, w) -> (k, n)``: the system, for batches (``w`` (k, n_w)).
    - ``x_signs`` (n, n): the sign of :math:`\\partial F_i / \\partial x_j`, constant on
      X x W for every input (eq. (7)); ``w_signs`` (n, n_w): the same for
      :math:`\\partial F_i / \\partial w_j` (eq. (8)). 0 marks a partial derivative that is
      identically zero (either argument may be used). Every entry must keep its sign on the
      whole of X x W (on X x W_l for each disturbance box) and for every input point, with
      F continuously differentiable. The source remarks after Example 3 that a continuous,
      piecewise differentiable F suffices; that needs a further hypothesis such as finitely
      many C^1 pieces or local Lipschitz continuity (a continuous function with derivative
      of one sign almost everywhere need not be monotone).
    - ``W``, ``origin``, ``certified``: as in :class:`DecompositionFunction`.

    Output i evaluates :math:`F_i` at :math:`(z^i, w^i)` with :math:`z^i_j = x_j` where the
    sign is nonnegative and :math:`\\hat x_j` where it is negative (likewise for w), so one
    evaluation of :math:`d` costs n evaluations of F (one per output). For this ``d`` the
    box of Thm. 1 is the tightest box around the reachable set (Prop. 2).
    """
    x_signs = np.asarray(x_signs, float)
    n = x_signs.shape[0]
    sx = _sign_matrix(x_signs, n, n, "x_signs")
    n_w = 0 if w_signs is None else np.asarray(w_signs).reshape(n, -1).shape[1]
    sw = _sign_matrix(w_signs if n_w else [], n, n_w, "w_signs")
    neg_x = sx < 0  # (n_out, n_x): use x_hat
    neg_w = sw < 0

    def d(x, w, x_hat, w_hat, u):
        k = x.shape[0]
        # stack output i's evaluation points: (n_out * k, .)
        Z = np.where(neg_x[:, None, :], x_hat[None], x[None]).reshape(n * k, n)
        Wv = np.where(neg_w[:, None, :], w_hat[None], w[None]).reshape(n * k, n_w)
        Uv = np.broadcast_to(u[None], (n,) + u.shape).reshape(n * k, u.shape[1])
        Y = np.asarray(F(Z, Uv, Wv), float).reshape(n, k, n)
        return Y[np.arange(n), :, np.arange(n)].T  # output i from block i

    return DecompositionFunction(
        d,
        n_w=n_w,
        W=W,
        origin=origin or "Prop. 1 from the sign pattern of the Jacobian",
        certified=certified,
        source=PROP1_SOURCE,
    )


def build_mixed_monotone_abstraction(
    decomposition: DecompositionFunction,
    X,
    inputs,
    cells,
    *,
    assume_invariant: bool = False,
    system=None,
    successor_sets: str = "union",
):
    """The interval finite state abstraction of [coogan2015efficient], Thm. 2, on a
    uniform grid of ``cells`` per axis of the box ``X`` (or a
    :class:`ddma.RectangularPartition` of exactly X with any edges, an interval partition in
    the sense of Def. 5, or cells of any size and place: :class:`ddma.AdaptiveBoxPartition`,
    :class:`ddma.BoxPartition`; the cells must not stick out of X, where ``d`` need not be a
    decomposition function), for the input points
    ``inputs`` (p, m) (the modes of the switched system (3); ``None`` for an autonomous
    system (2): one input point 0 of dimension 1, which ``d`` must ignore).
    ``assume_invariant``: F maps X into X (the setting of the source, Sec. 3.1), see
    :func:`ddma.methods.symbolic.build_box_abstraction`.

    For each cell, input and disturbance box, two evaluations of the decomposition function
    give a box containing the one-step reachable set (Thm. 1); the successors are the
    closed cells that meet one of the boxes (eq. (34), gridded search of Algorithm 3). A
    pair whose image leaves ``X`` is disabled (the source assumes F maps into X; disabling
    inputs keeps a feedback refinement, [reissig2017feedback] Def. V.2 and Prop. VII.1
    [elementary]). Returns a :class:`ddma.methods.symbolic.GridAbstraction`; with several
    disturbance boxes its ``first``/``last`` are the hull of the parts and
    ``successor_cells`` gives the exact union of eq. (34). ``successor_sets``: how synthesis
    reads that union, ``"union"`` (default: the transitions of eq. (34) for the boxes of
    Thm. 1, widened by a relative 1e-12 against rounding) or ``"hull"`` (the hull of the
    parts, a superset, still sound [elementary]).
    ``system``: the concrete (discrete-time) system record, the concrete side of
    :meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`.
    """
    from .symbolic import build_box_abstraction

    if inputs is None:
        inputs = np.zeros((1, 1))
    return build_box_abstraction(
        decomposition.box_image,
        X,
        inputs,
        cells,
        assume_invariant=assume_invariant,
        margin=decomposition.margin,
        assumption=decomposition.assumption(),
        how=(
            "box images from two evaluations of a decomposition function (Thm. 1), "
            f"{decomposition.n_boxes} disturbance box(es)"
        ),
        sources=(THM1_SOURCE, THM2_SOURCE, FRR_DEF),
        note=(
            "Thm. 2 gives the transition condition (33) for cells of the grid; with each "
            "state related to the one cell that locates it (a sub-relation of 'x in the "
            "closed cell'), (33) is the feedback refinement condition of Def. V.2 of "
            "reissig2017feedback for the inputs, which the concrete system and the "
            "abstraction share [elementary]; "
            + (
                "X is invariant by assumption (as in Sec. 3.1), so the part of a box outside "
                "X holds no successor"
                if assume_invariant
                else "pairs whose image leaves X are disabled (Def. V.2, Prop. VII.1 of "
                "reissig2017feedback) [elementary]"
            )
        ),
        system=system,
        method_name="ddma.mixed_monotone",
        successor_sets=successor_sets,
    )


def is_stuttering(
    decomposition: DecompositionFunction,
    lo,
    hi,
    inputs,
    n_max: int = 20,
) -> bool:
    """Whether the pair (cell ``[lo, hi]``, input points ``inputs``) is *stuttering*: no
    trajectory stays in the cell for ever under inputs from ``inputs``
    ([coogan2015efficient], Sec. 4.3, Algorithm 4).

    Iterates

    .. math::

        S_{k+1} = \\operatorname{box}\\Big(\\bigcup_{u, l} [y^{u,l}_1, y^{u,l}_2] \\cap S_0\\Big)

    from :math:`S_0 = [lo, hi]`, where :math:`[y_1, y_2]` is the box image of
    :math:`S_k` (Thm. 1) under input u and disturbance box l. If after some iteration no
    image meets the cell, the pair is stuttering (True); after ``n_max`` iterations the
    answer is False (not shown). One box covers the images of every input, so the answer
    also holds for switching among the inputs (Algorithm 4 keeps one box per mode; the
    sentence of eq. (36) reads as both; ddma uses the reading that covers switching).
    False is not a proof that a trajectory stays.
    """
    q_lo = np.asarray(lo, float).ravel()
    q_hi = np.asarray(hi, float).ravel()
    inputs = np.atleast_2d(np.asarray(inputs, float))
    z_lo, z_hi = q_lo.copy(), q_hi.copy()
    for _ in range(int(n_max)):
        new_lo, new_hi = None, None
        for u in inputs:
            ylo, yhi = decomposition.box_image(z_lo[None], z_hi[None], u[None])
            ylo, yhi = ylo.reshape(-1, q_lo.size), yhi.reshape(-1, q_lo.size)
            for a, b in zip(ylo, yhi):
                c, e = np.maximum(a, q_lo), np.minimum(b, q_hi)  # [y1, y2] meets the cell?
                if np.all(c <= e):
                    new_lo = c if new_lo is None else np.minimum(new_lo, c)
                    new_hi = e if new_hi is None else np.maximum(new_hi, e)
        if new_lo is None:
            return True
        z_lo, z_hi = new_lo, new_hi
    return False


def stuttering_cells(
    abstraction,
    decomposition: DecompositionFunction,
    inputs: Sequence[int] | None = None,
    n_max: int = 20,
) -> np.ndarray:
    """Boolean mask over the cells of a :func:`build_mixed_monotone_abstraction` result:
    True where the cell has a self-loop under every input in ``inputs`` (indices of the
    abstraction's input points; default all) and the pair is stuttering
    (:func:`is_stuttering`, Algorithm 4). Those self-loops can be removed for properties
    without the "next" operator ([coogan2015efficient], Sec. 4.3)."""
    idx = np.arange(abstraction.n_inputs) if inputs is None else np.asarray(inputs, int)
    pts = abstraction.U.points[idx]
    out = np.zeros(abstraction.n_states, bool)
    lo, hi = abstraction.X.cell_boxes(np.arange(abstraction.n_states))
    for q in range(abstraction.n_states):
        loops = [bool(np.isin(q, abstraction.successor_cells(q, p))) for p in idx]
        if loops and all(loops) and is_stuttering(decomposition, lo[q], hi[q], pts, n_max):
            out[q] = True
    return out


class MixedMonotoneSafetyController(Controller):
    """Maximal safety controller of a :func:`build_mixed_monotone_abstraction` result
    (:func:`safety_controller`); a :class:`ddma.Controller` whose guarantee rests on the
    abstraction's feedback refinement relation."""

    @property
    def guarantee(self) -> Guarantee:
        """From every state of the domain, the closed loop with the refined controller
        (any allowed input point of the cell of x) stays in the safe cells: Tabuada 2009,
        Thm. 6.6 (the maximal fixed point solves the abstract safety game) and Reissig et al.
        2017, Thm. VI.3 (refinement through the quantizer x -> cell of x for a feedback
        refinement relation). Depends on the abstraction's guarantee."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(SAFETY_SOURCE, REFINE_SOURCE),
            depends_on=(self.abstraction.guarantee,),
            note=(
                "static controller: any allowed input point of the cell of x; the safe cells "
                "lie inside the safe set, so the abstract specification is associated with "
                "the concrete one (Reissig et al. 2017, Def. VI.2) [elementary]; with several "
                "disturbance boxes synthesis uses the exact union of their successor cells "
                "(the transitions of Thm. 2), or, if the abstraction asks for it, their hull, "
                "a superset, which keeps the controller correct [elementary]"
            ),
        )


def safety_controller(abstraction, safe_lo, safe_hi) -> MixedMonotoneSafetyController:
    """Maximal safety controller of a :func:`build_mixed_monotone_abstraction` result for
    the box ``[safe_lo, safe_hi]``: the safe cells are the cells inside the box, and the
    greatest fixed point of the safety operator over them (Tabuada 2009, Thm. 6.6) is
    computed by :func:`ddma.safety`."""
    lo, hi = abstraction.X.cell_boxes(np.arange(abstraction.n_states))
    safe = np.all((lo >= np.asarray(safe_lo, float)) & (hi <= np.asarray(safe_hi, float)), 1)
    ctrl = safety(abstraction, safe)
    return MixedMonotoneSafetyController(ctrl.abstraction, ctrl.allowed, ctrl.domain)
