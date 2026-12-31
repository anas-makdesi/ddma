"""Verification through a latent space (Reed, Laurenti, Lahijanian 2025), in a form that is sound.

An encoder :math:`h` maps the state :math:`x \\in \\mathbb{R}^{n_x}` to a latent point
:math:`z = h(x) \\in \\mathbb{R}^{n_p}` with few coordinates. The finite abstraction lives on cells
q of the latent space, and a state is related to the cell of its latent point:
:math:`(x, q) \\in R \\iff h(x) \\in q` (`reed2025verification`, Def. 3). Because many states share
a latent point, the latent system is a difference inclusion :math:`z^+ \\in g(z)`,
:math:`g(z) = \\{h(f(x)) : h(x) = z\\}` (Def. 1).

What makes this sound is stated in ``R-0120``: every question about a cell is a question about **all
states that map into it**. ddma answers these with a *cover*: boxes that fill the state set, each
with a proven box around its latent image and one around the latent image of its successors
(:func:`latent_abstraction`). Then

- q has a transition to q' when some cover box has an image that meets q and a successor image
  that meets q';
- q is a **goal** cell only when every cover box whose image meets q lies in the goal set;
- q is an **unsafe** cell as soon as one such box meets the unsafe set.

Differences from the source. The source maps sets by sampling with a radius that is printed too
small, and its case studies take a cell as a goal cell when it lies in the image of the goal set,
although other states map there too (``R-0120``, items 5 and 6; ``goal_reading="image"`` reproduces
that and is marked as unsound). The source has no inputs; here a finite list of inputs is allowed,
which gives a feedback refinement relation (`reissig2017feedback`, Def. V.2): the controller reads
only the latent cell.

**Unknown dynamics.** :func:`inclusion_transitions` replaces the successor images by the source's
*inclusion GP* (Sec. 4.4): a Gaussian process on :math:`(z, c)` with an auxiliary coordinate
:math:`c \\in C` that tells apart the states behind one latent point. It rests on assumptions that
data cannot prove (Thm. 1; ``R-0120``, item 9), which the guarantee lists.

**The cost.** The latent grid is small, but the cover has the dimension of the state, or of the
source coordinates when the state is known to be a function of a few of them (``observe``), as in
the source's examples with 6 and 26 states.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Box,
    Citation,
    DiscreteTimeSystem,
    ExplicitTransitions,
    Guarantee,
    Method,
    Relation,
    RelationHolds,
    SpecificationSatisfied,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import InputPoints
from ..core.system.systems import FiniteTransitionSystem
from ..numerics.gaussian_process import GaussianProcess
from ..numerics.taylor import TaylorModel, taylor_variables

__all__ = [
    "LatentAbstraction",
    "LatentCells",
    "LatentController",
    "cover_grid",
    "encoder_image",
    "inclusion_transitions",
    "latent_abstraction",
]

SOURCE = "reed2025verification"
RESULT = "R-0120"
_LIMIT = 60_000_000  # rows of an intermediate table
_CHUNK = 5_000_000  # rows expanded at a time
_DENSE = 1_000_000_000  # flags of one byte


def cover_grid(X: Box, cells, *sets) -> RectangularPartition:
    """A grid on the box ``X`` with about ``cells`` cells per axis whose edges include the faces
    of the boxes ``sets`` (goal and unsafe sets), so that no cell is cut by them. ``cells`` may also
    be a list of edges per axis (cells of different widths); the faces are added."""
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    if not np.isscalar(cells) and np.ndim(cells[0]) == 1:  # edges given
        given = [np.asarray(e, float) for e in cells]
        if len(given) != lo.size or any(e[0] != a or e[-1] != b for e, a, b in zip(given, lo, hi)):
            raise ValueError("the edges of the cover must start and end at the faces of X")
        faces = [[v for S in sets for v in (S.lo[i], S.hi[i])] for i in range(lo.size)]
        return RectangularPartition(
            [np.unique(np.r_[e, [v for v in f if e[0] < v < e[-1]]]) for e, f in zip(given, faces)]
        )
    cells = np.broadcast_to(np.asarray(cells, int), lo.shape)
    edges = []
    for i in range(lo.size):
        faces = [v for S in sets for v in (float(S.lo[i]), float(S.hi[i])) if lo[i] < v < hi[i]]
        marks = np.unique([lo[i], hi[i], *faces])
        n = np.maximum(1, np.round(cells[i] * np.diff(marks) / (hi[i] - lo[i])).astype(int))
        parts = [np.linspace(a, b, k + 1)[:-1] for a, b, k in zip(marks[:-1], marks[1:], n)]
        edges.append(np.r_[np.concatenate(parts), hi[i]])
    return RectangularPartition(edges)


def encoder_image(encoder, observe: Callable | None = None) -> Callable:
    """The map from Taylor models of the state to boxes around the latent image, for an encoder
    with ``affine_image`` (:class:`~ddma.methods.latent_encoder.SkipNetwork`). ``observe``: the
    state as a function of the source coordinates, written with NumPy operations."""

    def image(m: TaylorModel) -> tuple:
        m = m if observe is None else observe(m)
        mid = 0.5 * (m.r_lo + m.r_hi)
        return encoder.affine_image(m.value + mid, m.linear, 0.5 * (m.r_hi - m.r_lo))

    return image


@dataclass(frozen=True, eq=False)
class LatentCells:
    """The relation :math:`x \\mapsto` cell of :math:`h(x)`, and the last state (``outside``) for
    states outside the domain ``X``: the witness of the feedback refinement relation."""

    partition: RectangularPartition
    encode: Callable
    X: Box
    name: str = field(default="latent_cells", init=False)

    def abstract_state(self, x_c):
        """The abstract state of each row of ``x_c`` (an int for one point)."""
        x = np.asarray(x_c, float)
        rows = np.atleast_2d(x)
        out = np.full(len(rows), self.partition.n_cells)
        ok = np.all((rows >= self.X.lo) & (rows <= self.X.hi), axis=1)
        if ok.any():
            out[ok] = self.partition.index_of(self.encode(rows[ok]))
        return int(out[0]) if x.ndim <= 1 else out

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_a`` is the abstract state of ``x_c``."""
        return bool(np.all(np.asarray(self.abstract_state(x_c)) == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "shape": list(self.partition.shape)}


class _NoInput(InputPoints):
    """The interface of a system without inputs: every abstract input is the empty input."""

    def concrete_inputs(self, x_c, x_a, u_a):
        """The input with no coordinates."""
        return np.zeros(0)


def _expand(first, last, shape) -> tuple:
    """``(row, flat index)`` of all cells in the index boxes ``first..last`` (rows)."""
    size = last - first + 1
    count = np.prod(size, axis=1)
    if count.sum() > _LIMIT:
        raise ValueError(f"{count.sum()} pairs: use a coarser latent grid or a finer cover")
    row = np.repeat(np.arange(len(first)), count)
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    flat, step = np.zeros(len(row), np.int64), 1
    for i in range(first.shape[1] - 1, -1, -1):
        k, d = np.divmod(k, size[row, i])
        flat += step * (first[row, i] + d)
        step *= shape[i]
    return row, flat


def _table(n_cells, shape, pairs) -> ExplicitTransitions:
    """Transitions from ``pairs``, one ``(cell, first, last, out)`` per input: successors of
    ``cell`` are the cells of the index box, and the outside state when ``out``. The outside state
    may go anywhere. A cell without any row has no transition."""
    n, n_p = n_cells + 1, len(pairs)
    # a flag per (cell, input, successor) while that fits in memory, else sorted keys
    flags = np.zeros(n * n_p * n, bool) if n * n_p * n <= _DENSE else None
    keys = []

    def add(key):
        if flags is None:
            keys.append(np.unique(key))
        else:
            flags[key] = True

    for p, (cell, first, last, out) in enumerate(pairs):
        f, la = np.ravel_multi_index(first.T, shape), np.ravel_multi_index(last.T, shape)
        _, i = np.unique((cell[~out] * n_cells + f[~out]) * n_cells + la[~out], return_index=True)
        cell_, first, last = cell[~out][i], first[~out][i], last[~out][i]
        total = np.cumsum(np.prod(last - first + 1, axis=1))
        cuts = np.searchsorted(total, np.arange(_CHUNK, total[-1] if len(total) else 0, _CHUNK))
        for part in np.split(np.arange(len(cell_)), np.unique(cuts)):
            r, q = _expand(first[part], last[part], shape)
            add((cell_[part][r] * n_p + p) * n + q)
        add((np.unique(cell[out]) * n_p + p) * n + n_cells)
        add((n_cells * n_p + p) * n + np.arange(n))
    key = np.flatnonzero(flags) if flags is not None else np.unique(np.concatenate(keys))
    pair, succ = key // n, key % n
    ptr = np.r_[0, np.cumsum(np.bincount(pair, minlength=n * n_p))]
    return ExplicitTransitions((np.diff(ptr) > 0).reshape(n, n_p), ptr, succ)


@dataclass(frozen=True, eq=False)
class LatentAbstraction:
    """The finite abstraction on latent cells. States 0..K-1 are the cells of ``partition`` and K is
    the state *outside* the domain X.

    - ``transitions``: the finite system; a cell in which no state can lie has no transition.
    - ``used`` (K,): cells that some state of X may map to.
    - ``goal``, ``maybe_goal`` (K,): all states of the cell, or at least possibly one, lie in the
      goal set. ``unsafe``, ``surely_unsafe`` (K,): possibly one state, or all of them, lie in the
      unsafe set.
    - ``inputs`` (|P|, n_u): the input points. ``cover``: the boxes of the state set.
    - ``sound``: False for the source's reading of the goal (``goal_reading="image"``).
    """

    partition: RectangularPartition
    transitions: ExplicitTransitions
    used: np.ndarray
    goal: np.ndarray
    maybe_goal: np.ndarray
    unsafe: np.ndarray
    surely_unsafe: np.ndarray
    inputs: np.ndarray
    encode: Callable
    X: Box
    cover: RectangularPartition
    assumptions: tuple = ()
    sound: bool = True
    learned: bool = False

    @property
    def n_cells(self) -> int:
        """K, the number of latent cells."""
        return self.partition.n_cells

    def abstract_state(self, x) -> np.ndarray:
        """The abstract state of each row of ``x``."""
        return LatentCells(self.partition, self.encode, self.X).abstract_state(np.atleast_2d(x))

    def _avoid(self):
        return np.r_[self.unsafe, True]

    def reach_avoid(self):
        """The cells from which the goal is reached while the unsafe set is avoided and X is never
        left (:class:`ddma.core.ReachResult`, last entry the outside state)."""
        ask_carry_over("reach_avoid", self.guarantee.claim.relation)
        return self.transitions.reach_avoid(np.r_[self.goal, False], self._avoid())

    def safety(self):
        """The largest set of cells that can be kept in X and off the unsafe set
        (:class:`ddma.core.SafetyResult`)."""
        ask_carry_over("safety", self.guarantee.claim.relation)
        return self.transitions.safety(~self._avoid())

    def answers(self) -> np.ndarray:
        """Per cell: 1 when every state in it reaches the goal while avoiding the unsafe set (under
        the controller of :meth:`reach_avoid`), -1 when none does whatever the inputs, 0 when
        undecided or when no state maps to the cell. The -1 is ddma's (``R-0120``, item 4): no path
        of the abstraction reaches a cell that may hold a goal state, except through cells whose
        states are all unsafe."""
        yes = self.reach_avoid().winning[:-1]
        ptr, succ = self.transitions.rows()
        n_p = self.transitions.n_inputs
        source = np.repeat(np.arange(ptr.size - 1), np.diff(ptr)) // n_p
        dead = np.r_[self.surely_unsafe & ~self.maybe_goal, True]
        can = np.r_[self.maybe_goal, False]
        while True:
            new = can.copy()
            new[source[can[succ]]] = True
            new &= ~dead
            if np.array_equal(new, can):
                break
            can = new
        return np.where(yes, 1, np.where(self.used & ~can[:-1], -1, 0))

    def controller(self, specification: str = "safety") -> LatentController:
        """The controller of :meth:`safety` or :meth:`reach_avoid` (``"reach_avoid"``) for the
        states of X; it reads only the latent cell."""
        if specification not in ("safety", "reach_avoid"):
            raise ValueError("specification must be 'safety' or 'reach_avoid'")
        res = self.safety() if specification == "safety" else self.reach_avoid()
        return LatentController(self, res.winning, res.allowed, specification)

    def share(self, mask) -> float:
        """The volume of the cells in ``mask`` over the volume of the used cells (the source's
        measure "%Vol", Table 1)."""
        lo, hi = self.partition.cell_boxes(np.arange(self.n_cells))
        v = np.prod(hi - lo, axis=1)
        return float(v[np.asarray(mask, bool) & self.used].sum() / v[self.used].sum())

    @property
    def guarantee(self) -> Guarantee:
        """The relation of the abstraction with its assumptions (``R-0120``, items 2 and 9)."""
        relation = Relation(
            "feedback_refinement",
            "concrete",
            None,
            witness=LatentCells(self.partition, self.encode, self.X),
            interface=(InputPoints if self.inputs.shape[1] else _NoInput)(self.inputs),
        )
        return Guarantee(
            RelationHolds(relation),
            assumptions=self.assumptions,
            sources=(
                Citation(SOURCE, "Defs. 1 and 3, Prop. 2, Thm. 2"),
                Citation("reissig2017feedback", "Def. V.2"),
            ),
            results=(RESULT,),
            note="images proven on a cover of X; floating point, not outward rounded",
        )

    def as_abstraction(self, system: DiscreteTimeSystem) -> Abstraction:
        """The record: ``system`` (known dynamics, state set X) is related to the finite system by a
        feedback refinement relation (`reissig2017feedback`, Def. V.2; ``R-0120``, item 2)."""
        if self.learned:
            raise ValueError("a record for a learned model needs an unknown concrete system")
        S = system.state_space
        if not (np.array_equal(S.lo, self.X.lo) and np.array_equal(S.hi, self.X.hi)):
            raise ValueError("the state set of the system must be the domain X")
        g = self.guarantee
        relation = g.claim.relation
        method = Method(
            "ddma.latent_abstraction",
            tuple(g.sources),
            {"latent_cells": list(self.partition.shape), "cover": list(self.cover.shape)},
        )
        abstract = FiniteTransitionSystem(self.transitions, name="T_latent")
        return Abstraction(system, abstract, relation, (g,), method)

    def __repr__(self) -> str:
        return (
            f"LatentAbstraction({self.partition.shape} latent cells, {int(self.used.sum())} used, "
            f"{self.cover.n_cells} cover boxes, {len(self.inputs)} inputs)"
        )


class LatentController:
    """A static controller on latent cells: the first allowed input point of the cell of
    :math:`h(x)`.

    ``domain`` (K + 1,): the winning abstract states. ``allowed`` (K + 1, |P|)."""

    def __init__(self, abstraction: LatentAbstraction, domain, allowed, specification: str):
        self.abstraction, self.specification = abstraction, specification
        self.domain, self.allowed = np.asarray(domain, bool), np.asarray(allowed, bool)

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in X and in a winning cell."""
        return self.domain[self.abstraction.abstract_state(x)]

    def safe_inputs(self, x) -> tuple:
        """``(u, has)``: the input at each row of ``x``, and whether there is one."""
        rows = self.allowed[self.abstraction.abstract_state(x)]
        has = rows.any(axis=1)
        u = np.where(has[:, None], self.abstraction.inputs[rows.argmax(axis=1)], np.nan)
        return u, has

    def safe_input(self, x):
        """The input at one state, or None."""
        u, has = self.safe_inputs(np.atleast_2d(x))
        return u[0] if has[0] else None

    @property
    def guarantee(self) -> Guarantee:
        """From every state of the domain the closed loop satisfies the specification, if the
        abstraction's guarantee holds (`reissig2017feedback`, Thm. VI.3; ``R-0120``, item 3)."""
        if not self.abstraction.sound:
            raise ValueError("no guarantee: goal cells were read off the image of the goal set")
        return Guarantee(
            SpecificationSatisfied(self.specification),
            sources=(Citation("reissig2017feedback", "Thm. VI.3"), Citation(SOURCE, "Thm. 2")),
            results=(RESULT,),
            depends_on=(self.abstraction.guarantee,),
            note="static controller that reads only the latent cell",
        )


def _batches(n, size):
    return (slice(i, i + size) for i in range(0, n, size))


def _relation_of(lo, hi, S, X):
    """Per cover box ``[lo, hi]`` of ``X``: whether it lies in the box ``S``, and whether it is
    needed to cover S: every point of S in X lies in a box with the second flag. Boxes that
    only touch S are left out, unless S is flat or meets X in a face only (``R-0120``, item 3)."""
    if S is None:
        none = np.zeros(len(lo), bool)
        return none, none
    inside = np.all((lo >= S.lo) & (hi <= S.hi), axis=1)
    if np.all(np.minimum(S.hi, X.hi) > np.maximum(S.lo, X.lo)):
        return inside, np.all((lo < S.hi) & (hi > S.lo), axis=1)
    return inside, np.all((lo <= S.hi) & (hi >= S.lo), axis=1)


def _sets(S) -> list:
    return [] if S is None else [S] if hasattr(S, "lo") else list(S)


def latent_abstraction(
    system: DiscreteTimeSystem,
    encoder,
    latent_cells,
    cover_cells,
    *,
    goal=None,
    unsafe=(),
    inputs=None,
    observe: Callable | None = None,
    image: Callable | None = None,
    step: Callable | None = None,
    latent_edges=None,
    goal_reading: str = "all states",
    assumptions: tuple = (),
    batch: int = 20_000,
) -> LatentAbstraction:
    """The latent abstraction of a known system (module docstring; ``R-0120``, items 1 to 4).

    Parameters
    ----------
    system : :math:`x^+ = f(x, u) + w` or :math:`f(x, u, w)` on a box X, ``dynamics`` written
        with NumPy operations (Taylor models are pushed through it); a disturbance set must be a
        box. With ``observe`` this is the system in the source coordinates s, and the state
        the encoder reads is :math:`o(s)`.
    encoder : maps rows of states to latent rows; with ``affine_image`` unless ``image`` is given.
    latent_cells : cells per latent axis, on the smallest box that holds the image of X.
    cover_cells : cells per axis of the cover of X, or its edges (:func:`cover_grid`).
    goal, unsafe : boxes in the coordinates of ``system`` (``unsafe``: one or several); the goal
        must not share interior points with an unsafe set inside X; states in both are never
        counted as goal.
    inputs : the input points (rows); default the single point of an input set of dimension 0.
    observe : :math:`o`, the state as a function of the source coordinates.
    image : replaces ``encoder_image(encoder, observe)``: Taylor models of source coordinates to
        ``(lo, hi)`` around the latent image.
    step : replaces the Taylor step: ``step(lo, hi, u) -> TaylorModel`` of the successors of the
        boxes under the input u, disturbance included.
    latent_edges : the latent grid's edges per axis, instead of ``latent_cells``; they must
        cover the image of X.
    goal_reading : ``"all states"`` (sound), or ``"image"``: the source's case studies, where a
        cell is a goal cell when it lies in the image of the goal set (App. B.7), here
        in a box around it (no cell if the goal has no width inside X). The result then says
        ``sound=False``.
    assumptions : further assumptions for the guarantee, such as those behind ``step``.
    """
    if goal_reading not in ("all states", "image"):
        raise ValueError("goal_reading must be 'all states' or 'image'")
    X = system.state_space
    if not hasattr(X, "lo") or not np.all(np.isfinite(np.r_[X.lo, X.hi])):
        raise TypeError("the state set must be a bounded box")
    unsafe = _sets(unsafe)
    if goal is not None and any(
        np.all(
            np.minimum(np.minimum(goal.hi, S.hi), X.hi)
            > np.maximum(np.maximum(goal.lo, S.lo), X.lo)
        )
        for S in unsafe
    ):
        raise ValueError("the goal overlaps an unsafe set")
    n_u = system.n_u
    if inputs is None:
        if n_u:
            raise ValueError("give the input points")
        inputs = np.zeros((1, 0))
    inputs = np.atleast_2d(np.asarray(inputs, float))
    if inputs.shape[1] != n_u:
        raise ValueError(f"inputs must have {n_u} columns")
    if n_u and not np.all(system.input_space.contains(inputs)):
        raise ValueError("an input point lies outside the input set of the system")
    image = encoder_image(encoder, observe) if image is None else image
    if step is None:
        step = _taylor_step(system)

    cover = cover_grid(X, cover_cells, *_sets(goal), *unsafe)
    lo, hi = cover.cell_boxes(np.arange(cover.n_cells))
    parts = [image(taylor_variables(lo[s], hi[s])) for s in _batches(len(lo), batch)]
    zl, zh = (np.concatenate(v) for v in zip(*parts))
    if latent_edges is None:
        a, b = zl.min(axis=0), zh.max(axis=0)
        P = RectangularPartition.uniform(a, b, latent_cells)
    else:
        P = RectangularPartition(latent_edges)
        if np.any(zl.min(axis=0) < P.lo) or np.any(zh.max(axis=0) > P.hi):
            raise ValueError("latent_edges do not cover the image of X")
    K = P.n_cells
    box, cell = _expand(*P.box_to_cells(zl, zh), P.shape)

    def some(flag):
        out = np.zeros(K, bool)
        out[cell[flag[box]]] = True
        return out

    used = some(np.ones(len(lo), bool))
    in_goal, meets_goal = _relation_of(lo, hi, goal, X)
    flags = [_relation_of(lo, hi, S, X) for S in unsafe]
    none = np.zeros(len(lo), bool)
    in_bad = np.any([f[0] for f in flags], axis=0) if flags else none
    meets_bad = np.any([f[1] for f in flags], axis=0) if flags else none
    if goal is None or (goal_reading == "image" and not in_goal.any()):
        good = np.zeros(K, bool)
    elif goal_reading == "all states":
        good = used & ~some(~in_goal)
    else:
        ql, qh = P.cell_boxes(np.arange(K))
        good = np.all((ql >= zl[in_goal].min(0)) & (qh <= zh[in_goal].max(0)), axis=1) & used

    pairs = []
    for u in inputs:
        first, last = np.zeros((len(lo), P.ndim), np.intp), np.zeros((len(lo), P.ndim), np.intp)
        out, gone = none.copy(), none.copy()
        for s in _batches(len(lo), batch):
            m = step(lo[s], hi[s], u)
            a, b = m.range()
            out[s] = np.any((a < X.lo) | (b > X.hi), axis=1)
            gone[s] = np.any((b < X.lo) | (a > X.hi), axis=1)
            wl, wh = image(m)
            # successors inside X have their latent point inside the grid
            first[s], last[s] = P.box_to_cells(np.clip(wl, P.lo, P.hi), np.clip(wh, P.lo, P.hi))
        # one row for the successors inside X and one for the outside state
        stay = ~gone[box]
        leave = out[box]
        c = np.r_[cell[stay], cell[leave]]
        b_ = np.r_[box[stay], box[leave]]
        mark = np.r_[np.zeros(stay.sum(), bool), np.ones(leave.sum(), bool)]
        pairs.append((c, first[b_], last[b_], mark))

    def encode(x):
        x = np.asarray(x, float)
        return encoder(x if observe is None else observe(x))

    if observe is not None:
        assumptions = (
            Assumption(
                "observation",
                "the state is the given function (observe) of the source coordinates",
            ),
            *assumptions,
        )
    given = (
        Assumption(
            "dynamics",
            "the dynamics are the function computed by the given code",
        ),
        *assumptions,
    )
    return LatentAbstraction(
        P, _table(K, P.shape, pairs), used, good, some(meets_goal), some(meets_bad),
        used & ~some(~in_bad), inputs, encode, X, cover, given, goal_reading == "all states",
    )  # fmt: skip


def _taylor_step(system):
    W = system.disturbance
    if W is not None:
        W = getattr(W, "support", W)
        if not hasattr(W, "lo"):
            raise TypeError("the disturbance set must be a box")
    n, m, n_w = system.n_x, system.n_u, system.n_w

    def step(lo, hi, u):
        k = len(lo)
        wl = np.broadcast_to(W.lo, (k, n_w)) if n_w else np.zeros((k, 0))
        wh = np.broadcast_to(W.hi, (k, n_w)) if n_w else np.zeros((k, 0))
        v = taylor_variables(np.hstack([lo, wl]), np.hstack([hi, wh]))
        return system.dynamics(v[:, :n], np.broadcast_to(u, (k, m)), v[:, n:])

    return step


def inclusion_transitions(
    labels: LatentAbstraction, gp: GaussianProcess, C: Box, c_cells, B
) -> LatentAbstraction:
    """The abstraction with successors from an inclusion GP (`reed2025verification`, Sec. 4.4,
    Thm. 1 and Prop. 2) in place of the known dynamics.

    ``labels``: a :class:`LatentAbstraction` whose cells, goal and unsafe cells are used (they need
    the encoder and the sets, not the dynamics); its transitions are not read. ``gp``: trained on
    rows :math:`(z_i, c_i)` and :math:`z_i^+`. ``C``: the box of the auxiliary coordinate, split
    into ``c_cells`` cells per axis (the source's partition V of C). ``B``: bound on the RKHS norm
    of each output.

    The successors of a cell are those of all its points with every :math:`c \\in C`. The part of a
    successor box outside the latent grid, or on cells no state maps to, leads to the outside state,
    where the source uses the state :math:`q_u`. As in the source's examples, X is assumed
    invariant, since a latent model cannot see where a state leaves X.
    """
    P = labels.partition
    if gp.n_out != P.ndim or gp.n_in != P.ndim + len(C.lo):
        raise ValueError("the GP must map (z, c) to one value per latent coordinate")
    q = np.flatnonzero(labels.used)
    ql, qh = P.cell_boxes(q)
    V = RectangularPartition.uniform(C.lo, C.hi, c_cells)
    vl, vh = V.cell_boxes(np.arange(V.n_cells))
    cell, first, last, out = [], [], [], []
    for a, b in zip(vl, vh):
        for s in _batches(len(q), 2000):
            k = len(q[s])
            lo, hi = gp.box_bounds(
                np.hstack([ql[s], np.tile(a, (k, 1))]), np.hstack([qh[s], np.tile(b, (k, 1))]), B
            )
            f, la = P.box_to_cells(np.clip(lo, P.lo, P.hi), np.clip(hi, P.lo, P.hi))
            cell.append(q[s])
            first.append(f)
            last.append(la)
            out.append(np.any((lo < P.lo) | (hi > P.hi), axis=1))
    cell, first, last, out = map(np.concatenate, (cell, first, last, out))
    n = len(cell)
    row, succ = _expand(first, last, P.shape)
    out |= np.bincount(row, weights=~labels.used[succ], minlength=n) > 0
    pair = (
        np.r_[cell, cell[out]],
        np.r_[first, first[out]],
        np.r_[last, last[out]],
        np.r_[np.zeros(n, bool), np.ones(int(out.sum()), bool)],
    )
    source = Citation(SOURCE, "Prop. 1, Thm. 1, Sec. 4.4")
    norms = np.broadcast_to(np.asarray(B, float), (gp.n_out,)).tolist()
    assumptions = (
        Assumption(
            "latent_lift",
            "h(f(x)) = G(h(x), c(x)) for one function G on the latent box times C, and c(x) in C, "
            "for every x in X; the c_i of the data are c(x_i); not checked",
            source=source,
        ),
        Assumption(
            "rkhs_norm",
            "every output of G lies in the space of the squared-exponential kernel with norm at "
            "most B; data cannot prove it",
            parameters={"B": norms, "smallest_possible": gp.norm().tolist()},
            source=source,
        ),
        Assumption("invariant_domain", "f(x) lies in X for every x in X", source=source),
    )
    fields = {k: getattr(labels, k) for k in labels.__dataclass_fields__}
    fields.update(
        transitions=_table(P.n_cells, P.shape, [pair]), learned=True,
        assumptions=(*(a for a in labels.assumptions if a.name != "dynamics"), *assumptions),
        inputs=np.zeros((1, 0)),
    )  # fmt: skip
    return LatentAbstraction(**fields)
