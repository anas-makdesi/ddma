"""Helpers shared by the recipes of the method catalogue (core change 7).

Applicability predicates (``_needs``), the grids and input points of the quick and full
budgets, the guarantee summary of a result, the certified sets of a symbolic controller
(:class:`CellSet`, :class:`LowerClosure`), and the complexity steps that several of Anas
Makdesi's methods share (each cited where its bound is stated). Recipes live next to their
methods (``ddma.methods.<module>_recipe``); this module only holds what several of them use.
"""

from __future__ import annotations

import numpy as np

from ..core import (
    Citation,
    is_discrete_time,
    is_static_map,
)
from ._entry import ComplexityStep, GuaranteeSummary
from ._knowledge import flips, knowledge

TAC = "makdesi2024datadriven"


THESIS = "makdesi2023thesis"


SYNTH = "makdesi2026synthesis"


EMBED = "makdesi2026embeddings"


AJELEYE = "ajeleye2023datadriven"


# ----------------------------------------------------------------------------- complexity
# Each step cites where its bound is stated (page/equation checked in the source PDF on
# 2026-12-07; an independent check confirmed every location); the cost is the source's,
# in COMPLEXITY_SYMBOLS. A step without a source is ddma's own derivation (new, unproven),
# from the implementation. Notes say what a cited bound leaves out and how ddma differs.

_THESIS_GROWTH = Citation(THESIS, "Sec. 3.1.2, Prop. 12 and p. 64 after eq. (3.27)")


_PSM_BUILD = ComplexityStep(
    "build",
    "O(K log|Q| + |Q|) per output",
    Citation(TAC, "Sec. II-C.2, Prop. 6"),
    "O(K + |Q|) on a uniform grid (thesis Sec. 2.3, Remark 4); the source leaves the "
    "factor n of the sweep over Q implicit (ddma: O(K sum_j log K_j + n m |Q|))",
)


_CELL_QUERY = ComplexityStep(
    "query",
    "O(sum_j log K_j) per point",
    Citation(TAC, "Sec. II-C.2 (cell of a point by binary search per component)"),
    "the source uses the search for data points while building; O(n) on a uniform grid",
)


_GROWTH_BUILD = ComplexityStep(
    "build",
    "O(K log|V| + |V| (max_j K_j + 1)) per output",
    _THESIS_GROWTH,
    "the source counts the work per cell and per vertex (4^n vertex pairs in the min-max "
    "of eqs. (3.26)-(3.27), the linear program of eqs. (3.24)-(3.25)) as constant; ddma "
    "reaches the vertex values by one sweep per axis, O(K 2^n + n |V|) per output (its "
    "equality with the fixed point of Prop. 11 is ddma's own claim)",
)


def _derived(step: str, cost: str, note: str = "") -> ComplexityStep:
    return ComplexityStep(step, cost, None, note)


_SYMBOLIC_STEPS = (
    _derived(
        "abstraction",
        "O(|Q| |P| (n_x n + sum_j log K_j)) + |Q| |P| model evaluations",
        "one successor box per (state cell, input cell): the model's bounds, then the "
        "cells the box meets (a search per axis)",
    ),
    _derived(
        "safety synthesis",
        "O(2^n_x |Q| |P| + (2^n_x + n_x) |Q|^2)",
        "ddma's fixed point (ddma.safety): each (state, input) pair is tested at most once "
        "in O(2^n_x) with a summed-area table; at most |Q| rounds, each rebuilding the table "
        "and re-checking one input per state",
    ),
)


# ----------------------------------------------------------------------------- applicability


def _needs(*what):
    """``applies`` predicate: task-level structure plus the knowledge the method needs."""

    def applies(b):
        if "map" in what and not is_static_map(b):
            return "needs a static map (the model task compares models of maps)"
        if "safety" in what:
            if not is_discrete_time(b):
                return "needs a discrete-time system"
            if b.spec.kind != "safety":
                return f"needs a safety specification (entry has {b.spec.kind!r})"
        k = knowledge(b)
        if k.excluded and ({"signs", "jacobian", "lower_closed"} & set(what)):
            return f"excluded: {k.excluded}"
        if "signs" in what and k.signs is None:
            return "needs monotonicity signs (entry is not known to be monotone)"
        if "jacobian" in what and k.J_lo is None:
            return "needs Jacobian bounds (none known for this entry)"
        if "w" in what and k.w_lo is None:
            return "needs disturbance bounds (none known for this entry)"
        if "bounded" in what:
            sets = [b.spec.sets["safe"]] + ([b.sets["X"]] if "X" in b.sets else [])
            if not all(
                hasattr(S, "lo") and np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))
                for S in sets
            ):
                return "needs a bounded X and safe set (a box set over them)"
        if "grid" in what and grid_domain(b) is None:
            return (
                "needs a bounded X and safe set, or a lower-closed safety specification of a "
                "monotone system with a bounded data domain sets['X_data'] to grid"
            )
        U_set = b.sets.get("U")
        if "grid" in what and U_set is not None and not hasattr(U_set, "lo"):
            return "needs a box input set to grid (the entry's inputs are a finite set)"
        if "grid" in what:
            n_x = b.n_x
            size = float(ctx_cells(b)) ** n_x
            if size > 5e6:
                return f"state grid too large for a symbolic abstraction ({size:.1e} cells)"
        if "lower_closed" in what:
            if k.signs is None:
                return "needs monotonicity signs"
            if flips(k.signs, b.n_x) is None:
                return "the signs admit no coordinate flips that make the system monotone"
            if lower_closed_order(b, require_X=False) is None:
                return "needs a lower-closed safe set (only upper bounds, in the sign order)"
        return None

    return applies


def input_points(U, k: int) -> np.ndarray:
    """The abstract inputs of a model-track method: the points of a finite input set (e.g.
    the modes of a switched system), else ``k`` points per axis of the input box, ends
    included."""
    if not hasattr(U, "lo") and hasattr(U, "points"):
        return np.asarray(U.points, float)
    m = len(U.lo)
    axes = [np.linspace(U.lo[j], U.hi[j], k) for j in range(m)]
    return np.array(np.meshgrid(*axes, indexing="ij")).reshape(m, -1).T


def ctx_cells(b) -> int:
    """Cells per axis of the quick budget of ``b`` (applicability is decided per entry)."""
    from ..comparison._core import default_budget

    return default_budget(b.id).cells


def _n_x(b) -> int:
    """State dimension of an entry or of a method's view of it."""
    n = getattr(b, "n_x", None)
    return int(n) if n is not None else int(b.system.n_x)


def lower_closed_order(b, require_X: bool = True):
    """The order in which the safety specification of ``b`` is lower closed, or ``None``.

    Returns the sign vector :math:`\\sigma` (state part, then input part) of an orthant
    order :math:`x \\preceq y \\iff \\sigma_i x_i \\le \\sigma_i y_i` in which the system is
    monotone (from the entry's known signs, :func:`~ddma.comparison.flips`, with either
    orientation of each independent part of the system) and the safe set, and X too when
    ``require_X``, are boxes that are lower closed: unbounded on the lower side of every
    coordinate in that order. Such a
    specification is the one of [saoud2026complete], Sec. II-B and VI-A, and
    [makdesi2026synthesis], Sec. 3.
    """
    k = knowledge(b)
    if k.signs is None or k.excluded or b.spec.kind != "safety":
        return None
    n = _n_x(b)
    s = flips(k.signs, n)
    if s is None:
        return None
    sets = [b.spec.sets.get("safe")] + ([b.sets.get("X")] if require_X else [])
    if not all(hasattr(S, "lo") and hasattr(S, "hi") for S in sets):
        return None
    # the flips are fixed up to one sign per connected part of the sign graph (state and
    # input coordinates linked by nonzero signs); try every choice of those signs
    comp = _sign_components(k.signs, n)
    n_comp = int(comp.max()) + 1
    if n_comp > 12:
        n_comp, comp = 1, np.zeros_like(comp)  # too many parts to enumerate: s and -s only
    for bits in range(2**n_comp):
        flip = np.array([1 - 2 * ((bits >> c) & 1) for c in range(n_comp)])
        sigma = s * flip[comp]
        sx = sigma[:n]
        if all(np.all(np.where(sx > 0, np.isneginf(S.lo), np.isposinf(S.hi))) for S in sets):
            return sigma
    return None


def _sign_components(signs, n_x: int) -> np.ndarray:
    """Connected part of each coordinate (states, then inputs) in the graph that links
    successor coordinate i with argument j where ``signs[i, j] != 0``."""
    S = np.asarray(signs)
    m = S.shape[1]
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n_x):
        for j in range(m):
            if S[i, j] != 0:
                parent[find(i)] = find(j)
    roots = [find(a) for a in range(m)]
    labels = {r: c for c, r in enumerate(dict.fromkeys(roots))}
    return np.array([labels[r] for r in roots])


def grid_domain(b):
    """The box a grid method partitions, or ``None``: X when X and the safe set are
    bounded; else, for a lower-closed specification of a monotone system
    (:func:`lower_closed_order`), the bounded data domain ``sets["X_data"]``, whose open
    sides (the lower sides in the order) are then crossed by projecting successors onto it
    (:func:`projection_box`, :class:`LowerClosure`, new, unproven, R-0025)."""
    X, S = b.sets.get("X"), b.spec.sets.get("safe")
    if not (hasattr(X, "lo") and hasattr(S, "lo")):
        return None
    if all(np.all(np.isfinite(B.lo)) and np.all(np.isfinite(B.hi)) for B in (X, S)):
        return X
    sigma = lower_closed_order(b)
    G = b.sets.get("X_data")
    if sigma is None or not hasattr(G, "lo"):
        return None
    if not (np.all(np.isfinite(G.lo)) and np.all(np.isfinite(G.hi)) and np.all(G.lo < G.hi)):
        return None
    if np.any(G.lo < X.lo) or np.any(G.hi > X.hi):  # the grid must lie in X
        return None
    return G


def projection_box(b):
    """``(lo, hi)`` of the projection :math:`p` onto the grid domain G across its open
    sides, or ``None`` when the grid domain is X itself: in the order
    :math:`\\sigma` of :func:`lower_closed_order`, :math:`p` raises each coordinate to G's
    bound on its lower side and leaves the others free, so :math:`z \\preceq p(z)` for all
    z (the hypothesis of R-0025)."""
    G = grid_domain(b)
    if G is None or G is b.sets.get("X"):
        return None
    sx = lower_closed_order(b)[: _n_x(b)]
    lo = np.where(sx > 0, np.asarray(G.lo, float), -np.inf)
    hi = np.where(sx < 0, np.asarray(G.hi, float), np.inf)
    return lo, hi


def _z_data(ctx):
    X, U, Xn = ctx.data()
    return np.hstack([X, U]), Xn


def _grid(lo, hi, cells, ctx):
    """``cells`` cells per axis on [lo, hi], uniform; with ``options["margin"] = c > 0`` the
    two outer cells per axis have width c (hi - lo) and the others are uniform, as in the
    experiments of TAC 2024, Sec. V."""
    from .. import RectangularPartition

    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    cells = int(cells)
    c = float(ctx.budget.options.get("margin", 0.0))
    if c <= 0 or cells < 3:
        return RectangularPartition.uniform(lo, hi, np.full(lo.size, cells))
    w = hi - lo
    return RectangularPartition.with_margins(
        lo, hi, lo + c * w, hi - c * w, np.full(lo.size, cells - 2)
    )


def _summary(guarantee) -> GuaranteeSummary:
    """The harness summary of the core guarantee of the object the run returns, so that the
    table and the object agree (M1 review, finding H4). Every safety result has the claim
    ``specification_satisfied`` (maintainer's decision, 2026-12-07)."""
    return GuaranteeSummary.from_guarantee(guarantee)


# ----------------------------------------------------------------------------- invariant sets


def inputs_one_by_one(safe_input, x):
    """``(u, has)`` from ``safe_input`` called on each row of ``x`` (``None`` or NaN: no
    input); the fallback of the batched ``safe_inputs`` capability."""
    x = np.atleast_2d(np.asarray(x, float))
    rows = [safe_input(r) for r in x]
    has = np.array([r is not None for r in rows], bool)
    m = next((np.asarray(r, float).size for r in rows if r is not None), 0)
    u = np.full((len(x), m), np.nan)
    for i in np.flatnonzero(has):
        u[i] = np.asarray(rows[i], float).reshape(-1)
    return u, has


class CellSet:
    """The winning set of a symbolic controller as a set with ``contains``/``safe_input``."""

    def __init__(self, controller):
        self.controller = controller
        self.X = controller.abstraction.X
        #: False when the guarantee covers most states of a cell but no given one (R-0097)
        self.certifies_points = bool(getattr(controller, "certifies_points", True))

    def contains(self, x):
        """Whether each row of ``x`` lies in a winning cell."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.asarray(self.X.contains(x), bool).copy()
        if out.any():
            q = np.ravel_multi_index(tuple(self.X.locate(x[out]).T), self.X.shape)
            out[out] = self.controller.domain[q]
        return out

    def safe_input(self, x):
        """The controller's input at ``x`` (centre of the first allowed input cell)."""
        return self.controller(np.asarray(x, float))

    def safe_inputs(self, x):
        """``(u, has)``: :meth:`safe_input` at all rows of ``x`` at once (the comparison's
        batched check; one state at a time when the controller has no ``inputs_at``)."""
        batch = getattr(self.controller, "inputs_at", None)
        if batch is not None:
            return batch(x)
        return inputs_one_by_one(self.safe_input, x)

    def steps_bound(self, x):
        """Proven worst-case number of steps to the target from each row of ``x`` (the
        controller's ``steps_bound``; ``inf`` everywhere when it has none, e.g. a safety
        controller)."""
        bound = getattr(self.controller, "steps_bound", None)
        if bound is None:
            return np.full(len(np.atleast_2d(np.asarray(x, float))), np.inf)
        return np.asarray(bound(x), float).reshape(-1)

    @property
    def guarantee(self):
        """The controller's guarantee."""
        return self.controller.guarantee


class LowerClosure:
    """The lower closure :math:`\\downarrow C` of a set C with a static controller, for a
    monotone system and a lower-closed safety specification (new, unproven, R-0025).

    ``inner`` has ``contains``, ``safe_input`` and ``guarantee`` (for example a
    :class:`CellSet`, whose cells give the boxes ``cells`` (lo, hi) of C). ``sigma``: the
    state signs of the order (:func:`lower_closed_order`). A state x is in
    :math:`\\downarrow C` when some y in C has :math:`x \\preceq y`; the certified input at
    x is the one of such a y. R-0025: if the system f is monotone in the order, C is
    controlled invariant for :math:`p \\circ f` with :math:`z \\preceq p(z)`, and C lies in
    a lower-closed safe set, then :math:`\\downarrow C` is controlled invariant for f with
    that input and lies in the safe set.

    The witness y is the point of a cell nearest to x in the order: x clipped to the cell,
    with the cell's upper bound replaced by the next float below it (cells are half-open),
    then checked with ``inner.contains``, so a witness is always in C (sound); a state
    whose only witnesses lie on a shared face may be missed (conservative).
    """

    #: most states per chunk of the membership test (fewer on large grids: each temporary
    #: array of a chunk has chunk x cells x n floats, kept to about 8 MB)
    CHUNK = 256

    def __init__(self, inner, cells, sigma, monotone_origin: str = ""):
        self.inner = inner
        lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in cells)
        self._lo, self._hi = lo, np.nextafter(hi, -np.inf)
        self.sigma = np.asarray(sigma, float).reshape(-1)
        self.monotone_origin = monotone_origin

    def _witness(self, x):
        """Rows of ``x``: (found mask, witness points y in C with x below y)."""
        x = np.atleast_2d(np.asarray(x, float))
        found = np.zeros(len(x), bool)
        y = np.array(x, copy=True)
        if len(self._lo) == 0 or len(x) == 0:
            return found, y
        # about 8 MB per temporary array of a chunk (chunk x cells x n floats)
        chunk = max(1, min(self.CHUNK, 1_000_000 // max(1, self._lo.size)))
        for a in range(0, len(x), chunk):
            xc = x[a : a + chunk]
            yc = np.clip(xc[:, None, :], self._lo[None], self._hi[None])
            ok = np.all(self.sigma * (yc - xc[:, None, :]) >= 0, axis=2)
            has = ok.any(axis=1)
            q = np.argmax(ok, axis=1)
            idx = np.flatnonzero(has)
            y[a + idx] = yc[idx, q[idx]]
            found[a + idx] = True
        if found.any():
            found[found] = np.asarray(self.inner.contains(y[found]), bool)
        return found, y

    def contains(self, x):
        """Whether each row of ``x`` lies in the lower closure (a witness was found)."""
        return self._witness(x)[0]

    def safe_input(self, x):
        """The certified input of a witness y above ``x`` in the order, or ``None``."""
        found, y = self._witness(np.asarray(x, float).reshape(1, -1))
        return self.inner.safe_input(y[0]) if found[0] else None

    def safe_inputs(self, x):
        """``(u, has)``: :meth:`safe_input` at all rows of ``x`` at once (the comparison's
        batched check): the witnesses of all rows, then the inner set's inputs there."""
        found, y = self._witness(x)
        idx = np.flatnonzero(found)
        if idx.size == 0:
            return np.full((len(y), 0), np.nan), found
        if hasattr(self.inner, "safe_inputs"):
            v, h = self.inner.safe_inputs(y[idx])
        else:
            v, h = inputs_one_by_one(self.inner.safe_input, y[idx])
        v = np.asarray(v, float).reshape(len(idx), -1)
        u = np.full((len(y), v.shape[1]), np.nan)
        has = np.zeros(len(y), bool)
        u[idx], has[idx] = v, np.asarray(h, bool)
        u[~has] = np.nan
        return u, has

    @property
    def guarantee(self):
        """``SpecificationSatisfied("safety")`` for the lower closure: new, unproven
        (R-0025), resting on the guarantee of C for the projected system and on the
        monotonicity of the system in the order."""
        from ..core.guarantee.guarantees import Assumption, Guarantee, SpecificationSatisfied

        mono = Assumption(
            "monotone",
            "f(x, u, w) <= f(y, u, w) whenever x <= y, for the order x <= y iff "
            "sigma_i x_i <= sigma_i y_i, for all states in the lower closure (R-0025 needs "
            "no more); from the entry's known signs: " + (self.monotone_origin or "given"),
            parameters={"sigma": self.sigma.tolist()},
            source=None,
        )
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=(mono,),
            status="new_unproven",
            depends_on=(self.inner.guarantee,),
            note="new, unproven (R-0025): the lower closure of a set that is controlled "
            "invariant for the projected system p o f (z <= p(z)) is controlled invariant "
            "for the monotone system f and safe for a lower-closed safe set; monotonicity: "
            + (self.monotone_origin or "given"),
            results=("R-0025",),
        )


def _lower_closure(b, cellset):
    """``cellset`` as a :class:`LowerClosure` when ``b`` is gridded on its data domain
    (:func:`grid_domain` is not X), else ``cellset`` itself; with the run note."""
    if projection_box(b) is None and grid_domain(b) is b.sets.get("X"):
        return cellset, ()
    X = cellset.X
    q = np.flatnonzero(cellset.controller.domain)
    k = knowledge(b)
    res = LowerClosure(
        cellset, X.cell_boxes(q), lower_closed_order(b)[: _n_x(b)], monotone_origin=k.origin
    )
    note = (
        "gridded on the data domain; successors leaving it through its open sides are "
        "projected onto it and the certified set is the lower closure of the winning cells, "
        "by the order of the specification (new, unproven, R-0025)",
    )
    return res, note


def _abstraction_metrics(abst, ctrl, n_samples):
    first = abst.first.astype(np.int64)
    last = abst.last.astype(np.int64)
    sizes = np.prod(last - first + 1, axis=-1)
    return {
        "n_samples": n_samples,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": int(sizes[abst.enabled].sum()),
    }


def _symbolic(b, ctx, model_fn, cuts_fn=None):
    """Safety through a symbolic abstraction of ``model_fn(X, U, Xn, joint partition)`` on the
    shared grid, or on ``cuts_fn(X, U, Xn, joint partition)``, a partition of the same box
    with other cuts."""
    from .. import RectangularPartition, SymbolicAbstraction, safety
    from ..comparison._tasks import safe_box

    X, U, Xn = ctx.data()
    Xs, Us = grid_domain(b), b.sets["U"]
    cells = ctx.budget.cells
    Xp = _grid(Xs.lo, Xs.hi, cells, ctx)
    Up = _grid(Us.lo, Us.hi, ctx.budget.options.get("input_cells", cells), ctx)
    joint = RectangularPartition.product(Xp, Up)
    if cuts_fn is not None:
        joint = cuts_fn(X, U, Xn, joint)
        Xp, Up = joint.project(range(Xp.ndim)), joint.project(range(Xp.ndim, joint.ndim))
    model = model_fn(X, U, Xn, joint)
    abst = SymbolicAbstraction(Xp, Up, model, projection=projection_box(b))
    S = safe_box(b)
    safe = abst.cells_inside(S.lo, S.hi)
    ctrl = safety(abst, safe)
    res, note = _lower_closure(b, CellSet(ctrl))
    return res, _abstraction_metrics(abst, ctrl, len(X)), note, abst.as_abstraction


KAZEMI = "kazemi2024datadriven"
