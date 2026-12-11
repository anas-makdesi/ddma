"""ddma's own methods, registered in the comparison harness.

Each registration names the method's source and states the guarantee its result carries.
Tasks: ``"model"`` (set-valued models of static maps) and ``"invariant_set"`` (controlled
invariant sets for safety specifications).
"""

from __future__ import annotations

import numpy as np

from ..core import (
    ANY_TRUE_TRANSITIONS,
    INDEPENDENT_DRAWS,
    NoRecord,
    is_discrete_time,
    is_static_map,
)
from ._core import (
    Citation,
    Complexity,
    ComplexityStep,
    GuaranteeSummary,
    Outcome,
    default_budget,
    register,
)
from ._knowledge import flips, knowledge
from ._records import map_record
from ._tasks import safe_box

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

COMPLEXITY = {
    "ddma.minimal_simulating_map": Complexity(
        (
            _derived("build", "O(K n)", "keeps the (sign-flipped) samples"),
            ComplexityStep(
                "query",
                "O(K) per point",
                Citation(TAC, "Sec. II-C.2 (straightforward algorithm: O(|K| x |Q|))"),
                "one pass over the data per evaluation point, read from the source's bound "
                "for all |Q| cells; ddma: O(K n m) per point",
            ),
        )
    ),
    "ddma.partitioned_simulating_map": Complexity((_PSM_BUILD, _CELL_QUERY)),
    "ddma.bounded_derivatives.two_matrix": Complexity(
        (
            _derived(
                "build",
                "O(K sum_j log K_j + K n m + n m |Q|)",
                "the data transformed by the two matrices of thesis Sec. 3.1.1, Prop. 9, then "
                "two partitioned maps (TAC Prop. 6) sharing one search",
            ),
            _derived(
                "query",
                "O(sum_j log K_j + n m) per point",
                "the cell, then the affine bounds of eqs. (3.8)-(3.9) on it",
            ),
        )
    ),
    "ddma.bounded_derivatives.all_matrix": Complexity(
        (
            _derived(
                "build",
                "O(K sum_j log K_j + m 2^n (K n + n |Q|))",
                "one partitioned map per slope choice, 2^n choices per output (thesis Sec. "
                "3.1.1, Remark 5), sharing one search",
            ),
            _CELL_QUERY,
        )
    ),
    "ddma.bounded_derivatives.lin_mono": Complexity(
        (
            _derived(
                "build",
                "O(K sum_j log K_j + m 2^n (K n + n |Q|)) + 2 m |Q| linear programs",
                "as all_matrix, then one linear program per cell, output and bound (eqs. "
                "(3.6)-(3.7), with one constraint per slope choice: n + 1 variables, 2^n "
                "constraints); each LP's cost depends on the solver",
            ),
            _CELL_QUERY,
        )
    ),
    "ddma.bounded_derivatives.growth": Complexity((_GROWTH_BUILD, _CELL_QUERY)),
    "ddma.bounded_derivatives.lin_growth": Complexity(
        (
            _GROWTH_BUILD,
            _derived(
                "final step",
                "2 m |Q| linear programs",
                "eqs. (3.24)-(3.25): one LP per cell, output and bound, counted as constant "
                "in the cited bound; each LP's cost depends on the solver",
            ),
            _CELL_QUERY,
        )
    ),
    "ddma.growth_map": Complexity(
        (
            _GROWTH_BUILD,
            _derived(
                "slab step",
                "O(K n sum_j |Q| / K_j)",
                "ddma's default local='slab' refinement (not in the source), NumPy path; the "
                "compiled kernel costs O(n 3^n) per point plus O(n 3^n |Q|)",
            ),
            _CELL_QUERY,
        )
    ),
    "ddma.symbolic.monotone": Complexity(
        (
            ComplexityStep(
                "model",
                "O(K log(|Q||P|) + |Q||P|) per state coordinate",
                Citation(TAC, "Sec. II-C.2, Prop. 6; Sec. III-B"),
                "Prop. 6 on the partition of X x U (|Q||P| cells), as Sec. III-B builds it",
            ),
            *_SYMBOLIC_STEPS,
        )
    ),
    "ddma.symbolic.bounded_derivatives": Complexity(
        (
            ComplexityStep(
                "model",
                "O(K log|V| + |V| (max_j K_j + 1)) per state coordinate",
                _THESIS_GROWTH,
                "on the grid of X x U; see the growth model for what the bound leaves out",
            ),
            *_SYMBOLIC_STEPS,
        )
    ),
    "ddma.symbolic.bounded_derivatives.estimated": Complexity(
        (
            _derived(
                "bound estimation",
                "n_x linear programs + O(N_w n n_x)",
                "TAC Sec. IV: step 1, one LP (32) per state coordinate over N_lp sampled pairs "
                "(2n + 1 variables, N_lp + n constraints); step 2, eq. (33) over N_w pairs",
            ),
            ComplexityStep(
                "model",
                "O(K log|V| + |V| (max_j K_j + 1)) per state coordinate",
                _THESIS_GROWTH,
                "on the grid of X x U; see the growth model for what the bound leaves out",
            ),
            *_SYMBOLIC_STEPS,
        )
    ),
    "ddma.monotone_envelope": Complexity(
        (
            ComplexityStep(
                "preprocessing (autonomous case)",
                "O(K)",
                Citation(SYNTH, "Sec. 4.4 (1)"),
            ),
            ComplexityStep(
                "search (autonomous case)",
                "O(C_max^n_x) nodes, unpruned",
                Citation(SYNTH, "Sec. 4.4 (2)"),
                "work per node not counted; pruning reduces the nodes in practice",
            ),
            ComplexityStep(
                "skyline (autonomous case)",
                "O(M log M + M^2)",
                Citation(SYNTH, "Sec. 4.4 (3)"),
            ),
            _derived(
                "ddma's search, controlled case",
                "O(C_max^(2 n_x) (n_x + m))",
                "the source states no cost for the controlled case (Sec. 5); ddma searches "
                "layer by layer and keeps only the maximal partial corners of each layer",
            ),
        )
    ),
    "ddma.symbolic.growth_bound": Complexity(
        (
            _derived(
                "abstraction",
                "|Q| |P| (N + 1) simulations + |Q| |P| n_x linear programs (n_x variables, "
                "N (N + 1) / 2 constraints each)",
                "the source states no cost; one scenario program (13) per (cell, input), split "
                "by rows of Theta (docs/methods/ajeleye2023.md, Complexity); N = k^n_x samples "
                "per cell and input",
            ),
            _SYMBOLIC_STEPS[1],
        )
    ),
    "ddma.embedding_envelope": Complexity(
        (
            _derived(
                "build",
                "O(K^2 n_x n log n)",
                "the source examines all unordered pairs of data points (Sec. 5); each pair's "
                "box check is a closed-form max-min with a sort over n coordinates",
            ),
            _derived("query", "O(B n_x) per point"),
        )
    ),
}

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
    from ._core import default_budget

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


# ----------------------------------------------------------------------------- model task


@register(
    "ddma.minimal_simulating_map",
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.minimal_simulating_map"],
    task="model",
    applies=_needs("map", "signs"),
    sources=[Citation(TAC, "Thm. 1")],
    description="minimal (a.e.) simulating map of the samples used (pointwise, no partition); "
    "uses at most options['msm_points'] (default 20,000) samples, as each query costs "
    "O(samples)",
)
def _msm(b, ctx):
    from .. import MinimalSimulatingMap

    k = knowledge(b)
    X, U, Y = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("msm_points", 20_000)))
    Z = np.hstack([X, U])
    m = MinimalSimulatingMap(Z, Y, k.w_lo, k.w_hi, signs=k.signs)
    g = _summary(m.guarantee)
    note = ("evaluated lazily: its cost is in query_time_s, not runtime_s",)
    n = {"n_samples": len(Z), "representation_size": len(Z)}
    rec = map_record(
        b, m, m.guarantee, name="ddma.MinimalSimulatingMap", n_r=Y.shape[1],
        parameters={"n_samples": len(Z)}, w_lo=k.w_lo, w_hi=k.w_hi,
    )  # fmt: skip
    return Outcome(g, m, n, "data points", note, record=rec)


@register(
    "ddma.partitioned_simulating_map",
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.partitioned_simulating_map"],
    task="model",
    applies=_needs("map", "signs"),
    sources=[Citation(TAC, "Thm. 2")],
    description="minimal interval-valued simulating map on a rectangular partition",
)
def _psm(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)
    Z, Y = _z_data(ctx)
    D = b.sets["Z"]
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    m = PartitionedSimulatingMap.from_data(Z, Y, P, k.w_lo, k.w_hi, signs=k.signs)
    g = _summary(m.guarantee)
    n = {"n_samples": len(Z), "representation_size": P.n_cells}
    rec = map_record(
        b, m, m.guarantee, name="ddma.PartitionedSimulatingMap", n_r=Y.shape[1],
        parameters={"cells": list(map(int, P.shape))}, w_lo=k.w_lo, w_hi=k.w_hi,
    )  # fmt: skip
    return Outcome(g, m, n, "cells", record=rec)


class _MapBounds:
    """``bounds(z)`` of a BoundedDerivativeModel fitted to a static map (z split as x, u)."""

    def __init__(self, model, n_out):
        self.model, self.n_out = model, n_out

    def bounds(self, Z):
        return self.model.bounds(Z[:, : self.n_out], Z[:, self.n_out :])


_APPROACHES = {
    "two_matrix": (1, "Sec. 3.1.1, Prop. 9"),
    "all_matrix": (2, "Sec. 3.1.1, Prop. 9, Remark 5"),
    "lin_mono": (3, "Sec. 3.1.1, Prop. 9, Remark 5, eqs. (3.6)-(3.7)"),
    "growth": (4, "Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.26)-(3.27)"),
    "lin_growth": (5, "Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.24)-(3.25)"),
}


def _register_bdm(method, number, location):
    @register(
        f"ddma.bounded_derivatives.{method}",
        data_needs=ANY_TRUE_TRANSITIONS,
        complexity=COMPLEXITY[f"ddma.bounded_derivatives.{method}"],
        task="model",
        applies=_needs("map", "jacobian"),
        sources=[Citation(THESIS, location)],
        parameters={"method": method, "approach": number},
        description=f"bounded-derivative model, approach {number} of the thesis ({method})",
    )
    def _bdm(b, ctx):
        from .. import BoundedDerivativeModel

        k = knowledge(b)
        Z, Y = _z_data(ctx)
        n_out = Y.shape[1]
        if Z.shape[1] < n_out:
            raise ValueError("the map has more outputs than inputs")
        D = b.sets["Z"]
        P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
        J_lo, J_hi = k.J_lo, k.J_hi
        model = BoundedDerivativeModel.from_data(
            Z[:, :n_out], Z[:, n_out:], Y, P,
            J_lo[:, :n_out], J_hi[:, :n_out], J_lo[:, n_out:], J_hi[:, n_out:],
            k.w_lo, k.w_hi, method=method,
        )  # fmt: skip
        g = _summary(model.guarantee)
        n = {"n_samples": len(Z), "representation_size": P.n_cells}
        res = _MapBounds(model, n_out)
        rec = map_record(
            b, res, model.guarantee, name="ddma.BoundedDerivativeModel", n_r=n_out,
            parameters={"method": method, "cells": list(map(int, P.shape))},
            w_lo=k.w_lo, w_hi=k.w_hi,
        )  # fmt: skip
        return Outcome(g, res, n, "cells", record=rec)


for _method, (_number, _loc) in _APPROACHES.items():
    _register_bdm(_method, _number, _loc)


@register(
    "ddma.growth_map",
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.growth_map"],
    task="model",
    applies=_needs("map", "jacobian"),
    sources=[Citation(THESIS, "Sec. 3.1.2, Prop. 7, Prop. 10")],
    parameters={"local": "slab", "final": "box"},
    description="GrowthMap: growth cones at the grid vertices and on the cells' slabs",
)
def _growth(b, ctx):
    from .. import GrowthMap

    k = knowledge(b)
    Z, Y = _z_data(ctx)
    if Y.shape[1] != 1:
        raise ValueError("GrowthMap models one output")
    D = b.sets["Z"]
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    m = GrowthMap.from_data(Z, Y[:, 0], P, k.J_lo[0], k.J_hi[0], k.w_lo[0], k.w_hi[0])
    g = _summary(m.guarantee)
    n = {"n_samples": len(Z), "representation_size": P.n_cells}
    res = _Scalar(m)
    rec = map_record(
        b, res, m.guarantee, name="ddma.GrowthMap", n_r=1,
        parameters={"cells": list(map(int, P.shape))}, w_lo=k.w_lo, w_hi=k.w_hi,
    )  # fmt: skip
    return Outcome(g, res, n, "cells", record=rec)


class _Scalar:
    """Adds the output axis to the bounds of a one-output model."""

    def __init__(self, m):
        self.m = m

    def bounds(self, Z):
        lo, hi = self.m.bounds(Z)
        return np.asarray(lo).reshape(-1, 1), np.asarray(hi).reshape(-1, 1)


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
        from ..core.guarantees import Assumption, Guarantee, SpecificationSatisfied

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


def _symbolic(b, ctx, model_fn):
    from .. import RectangularPartition, SymbolicAbstraction, safety

    X, U, Xn = ctx.data()
    Xs, Us = grid_domain(b), b.sets["U"]
    cells = ctx.budget.cells
    Xp = _grid(Xs.lo, Xs.hi, cells, ctx)
    Up = _grid(Us.lo, Us.hi, ctx.budget.options.get("input_cells", cells), ctx)
    joint = RectangularPartition.product(Xp, Up)
    model = model_fn(X, U, Xn, joint)
    abst = SymbolicAbstraction(Xp, Up, model, projection=projection_box(b))
    S = safe_box(b)
    safe = abst.cells_inside(S.lo, S.hi)
    ctrl = safety(abst, safe)
    res, note = _lower_closure(b, CellSet(ctrl))
    return res, _abstraction_metrics(abst, ctrl, len(X)), note, abst.as_abstraction


@register(
    "ddma.symbolic.monotone",
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.symbolic.monotone"],
    task="invariant_set",
    applies=_needs("safety", "signs", "grid"),
    sources=[Citation(TAC, "Thm. 2, Thm. 3")],
    description="partitioned simulating map, symbolic abstraction, maximal safety controller",
)
def _sym_monotone(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)

    def model(X, U, Xn, joint):
        return PartitionedSimulatingMap.from_data(
            np.hstack([X, U]), Xn, joint, k.w_lo, k.w_hi, signs=k.signs
        )

    res, m, note, record = _symbolic(b, ctx, model)
    g = _summary(res.guarantee)
    return Outcome(g, res, m, "winning cells", note, record=record)


@register(
    "ddma.symbolic.bounded_derivatives",
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.symbolic.bounded_derivatives"],
    task="invariant_set",
    applies=_needs("safety", "jacobian", "grid"),
    sources=[Citation(THESIS, "Sec. 3.1.2, Prop. 10; Sec. 4.4.1, Thm. 3")],
    parameters={"method": "growth"},
    description="bounded-derivative model (growth), symbolic abstraction, maximal safety "
    "controller",
)
def _sym_bdm(b, ctx):
    from .. import BoundedDerivativeModel

    k = knowledge(b)
    n = b.n_x

    def model(X, U, Xn, joint):
        return BoundedDerivativeModel.from_data(
            X, U, Xn, joint, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:],
            k.w_lo, k.w_hi, features=k.features, method="growth",
        )  # fmt: skip

    res, m, note, record = _symbolic(b, ctx, model)
    g = _summary(res.guarantee)
    notes = note + (
        "a model with successor_bounds is not a simulating map S = sigma o phi: the relation "
        "is new, unproven (R-0010)",
    )
    return Outcome(g, res, m, "winning cells", notes, record=record)


def _needs_flow(b):
    k = knowledge(b)
    if k.flow is None:
        return "needs Lipschitz bounds of the sampled flow (none known for this entry)"
    period = getattr(b.time, "period", None)
    if period is None or abs(float(period) - k.flow.tau) > 1e-12 * max(1.0, k.flow.tau):
        return "the flow bounds are for another sampling period"
    if not np.any(np.asarray(k.flow.w_bar, float) * k.flow.tau > 0):
        return (
            "needs a disturbance bound w_bar > 0 in some coordinate: with w_bar tau = 0 the "
            "pairs l = l' of program (13) are infeasible (ajeleye2023datadriven, Eq. (13); "
            "see ddma.methods.growth_bound.fit_growth_matrix)"
        )
    reason = _needs("grid")(b)
    if reason is not None:
        return reason
    # one Python-level step per (cell, input): n_x small linear programs and k^n_x + 1
    # simulations; keep the quick preset to minutes
    budget = default_budget(b.id)
    n_lp = budget.cells**b.n_x * int(budget.options.get("input_cells", budget.cells)) ** b.n_u
    n_lp *= b.n_x
    if n_lp > GROWTH_BOUND_MAX_LPS:
        return f"too many growth-bound linear programs for the quick budget ({n_lp:.1e})"
    return None


#: Most linear programs (cells x inputs x n_x) the growth-bound method accepts per run.
GROWTH_BOUND_MAX_LPS = 50_000


def _growth_bound_run(bias):
    def run(b, ctx):
        from .. import RectangularPartition
        from ..methods.growth_bound import (
            LipschitzBounds,
            build_growth_bound_abstraction,
            safety_controller,
        )

        F = knowledge(b).flow
        Xs, Us = grid_domain(b), b.sets["U"]
        opts = ctx.budget.options
        cells = ctx.budget.cells
        Xp = RectangularPartition.uniform(Xs.lo, Xs.hi, np.full(b.n_x, cells))
        Up = RectangularPartition.uniform(
            Us.lo, Us.hi, np.full(b.n_u, int(opts.get("input_cells", cells)))
        )
        lo, hi = Up.cell_boxes(np.arange(Up.n_cells))
        inputs = (lo + hi) / 2  # abstract inputs: centres of the input grid
        L = LipschitzBounds(F.L_x, F.L_w, origin="given" if F.certified else "estimated")
        k = int(opts.get("subcells", 3))
        abst = build_growth_bound_abstraction(
            b.simulate, Xp, inputs, F.w_bar, F.tau, L, k, bias=bias,
            rng=ctx.rng("growth-bound-samples"),
        )  # fmt: skip
        S = safe_box(b)
        ctrl = safety_controller(abst, S.lo, S.hi)
        n_sim = abst.n_states * abst.n_inputs * (abst.n_samples + 1)
        metrics = {
            "n_samples": n_sim,
            "representation_size": int(ctrl.domain.sum()),
            "n_abstract_states": abst.n_states,
            "n_abstract_inputs": abst.n_inputs,
            "n_transitions": abst.n_transitions(),
        }
        notes = (
            f"{abst.n_samples} simulator queries per (cell, input) plus the cell centre; "
            f"Lipschitz bounds of the flow: {F.origin}",
        )
        if not abst.enabled.any():
            notes += (
                "every (cell, input) pair is disabled: the reach box of the growth bound "
                "leaves the state set (mean radius "
                + ", ".join(f"{r:.3g}" for r in abst.reach.reshape(-1, b.n_x).mean(axis=0))
                + ")",
            )
        res, lc_note = _lower_closure(b, CellSet(ctrl))
        if lc_note:
            lc_note = (
                "gridded on the data domain; successors that leave it disable their pair (no "
                "projection: the growth-bound abstraction has no projection box), and the "
                "certified set is the lower closure of the winning cells, by the order of "
                "the specification (new, unproven, R-0025)",
            )
        return Outcome(
            _summary(res.guarantee), res, metrics, "winning cells", lc_note + notes,
            record=abst.as_abstraction,
        )  # fmt: skip

    return run


for _name, _bias, _desc in (
    (
        "ddma.symbolic.growth_bound",
        "corrected",
        "data-driven growth bounds (Ajeleye et al. 2023) with ddma's corrected bias, "
        "feedback refinement abstraction, maximal safety controller",
    ),
    (
        "ddma.symbolic.growth_bound.paper_bias",
        "paper",
        "data-driven growth bounds (Ajeleye et al. 2023) with the bias of its Eq. (14), "
        "feedback refinement abstraction, maximal safety controller",
    ),
):
    register(
        _name,
        complexity=COMPLEXITY["ddma.symbolic.growth_bound"],
        task="invariant_set",
        applies=_needs_flow,
        sources=[Citation(AJELEYE, "Sec. III, Thm. 2, Alg. 1")],
        parameters={
            "bias": _bias,
            "subcells": "options, default 3 per axis (N = 3^n_x samples per cell and input)",
            "inputs": "centres of the input grid (options input_cells, else cells per axis)",
        },
        description=_desc,
        access="simulator",
        version="2",  # 2: ddma's small simplex instead of HiGHS (may pick another optimum)
    )(_growth_bound_run(_bias))


def _needs_scipy(b):
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    return _needs("safety", "jacobian", "grid")(b)


@register(
    "ddma.symbolic.bounded_derivatives.estimated",
    data_needs=INDEPENDENT_DRAWS,
    complexity=COMPLEXITY["ddma.symbolic.bounded_derivatives.estimated"],
    task="invariant_set",
    applies=_needs_scipy,
    sources=[
        Citation(TAC, "Sec. IV, Prop. 9"),
        Citation(THESIS, "Sec. 3.1.2, Prop. 10; Sec. 4.4.1, Thm. 3"),
    ],
    parameters={
        "method": "growth",
        "n_lp_pairs": "options, default 5,000",
        "n_w_pairs": "options, default 100,000 (step-2 pairs in all; Prop. 9 counts only "
        "the disjoint matching, N = floor(K''/2))",
        "beta": "options, default 1e-3 (the confidence parameter of the estimated-bounds "
        "record, Prop. 9; it changes no table entry, since the claim is conditional)",
    },
    description="as ddma.symbolic.bounded_derivatives, with Jacobian and disturbance bounds "
    "estimated from the same data (TAC 2024, Sec. IV)",
)
def _sym_bdm_est(b, ctx):
    from .. import BoundedDerivativeModel, estimate_derivative_bounds
    from ..core import estimated_bounds_assumptions
    from ..core._views import default_model_assumptions

    n = b.n_x
    k = knowledge(b)
    X, U, Xn = ctx.data()
    opts = ctx.budget.options
    a_lo, a_hi, w, info = estimate_derivative_bounds(
        np.hstack([X, U]), Xn, int(opts.get("n_lp_pairs", 5_000)),
        int(opts.get("n_w_pairs", 100_000)), rng=ctx.rng("estimate-bounds"),
        w_weight=float(opts.get("w_weight", 50.0)), full_output=True,
    )  # fmt: skip
    # the model carries the estimated-bounds records, so its guarantee (and the
    # controller's) is conditional, as the summary is (M1 review, H4 / D1)
    records = estimated_bounds_assumptions(
        info["n_scenarios"], float(opts.get("beta", 1e-3)), n, a_lo, a_hi, w
    )

    def model(X, U, Xn, joint):
        mdl = BoundedDerivativeModel.from_data(
            X, U, Xn, joint, a_lo[:, :n], a_hi[:, :n], a_lo[:, n:], a_hi[:, n:], -w, w,
            features=k.features, method="growth",
        )  # fmt: skip
        # the estimated records replace the given Jacobian and disturbance bounds; the
        # model's other assumptions (sparsity of features, a known part) stay
        given = default_model_assumptions(mdl)
        keep = tuple(a for a in given if a.name not in ("jacobian_bounds", "disturbance_bounds"))
        mdl.assumption_records = records + keep
        return mdl

    res, m, lc_note, record = _symbolic(b, ctx, model)
    g = _summary(res.guarantee)
    notes = lc_note + (
        "worst-case claim conditional on estimated bounds: Prop. 9 bounds the probability "
        "that a fresh pair of samples violates the growth inequality, not the bounds "
        "everywhere; the bounds are estimated on a split of the model's own data (LP and "
        "w steps on disjoint points, Prop. 9 with N = floor(K''/2) independent pairs), "
        "assuming i.i.d. samples",
    )
    return Outcome(g, res, m, "winning cells", notes, record=record)


@register(
    "ddma.monotone_envelope",
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.monotone_envelope"],
    task="invariant_set",
    applies=_needs("safety", "signs", "lower_closed"),
    sources=[Citation(SYNTH, "Thm. 1")],
    description="gridless safe envelope of a monotone system (union of lower sets)",
)
def _mono_env(b, ctx):
    from ..methods.invariance import monotone_envelope

    k = knowledge(b)
    n = b.n_x
    s = lower_closed_order(b, require_X=False)
    X, U, Xn = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("envelope_points", 5000)))
    safe, Us = b.spec.sets["safe"], b.sets["U"]
    env = monotone_envelope(
        X, Xn, U, k.w_lo, k.w_hi, x_lo=safe.lo, x_hi=safe.hi,
        state_signs=s[:n], input_signs=s[n:], u_lo=Us.lo, u_hi=Us.hi,
    )  # fmt: skip
    notes = ()
    if np.any(s != 1):
        notes = (
            "coordinate flips applied (the source treats a monotone increasing system): "
            "new, unproven (R-0022)",
        )
    g = _summary(env.guarantee)
    return Outcome(
        g, env, {"n_samples": len(X), "representation_size": env.n_corners}, "corners", notes,
        record=NoRecord(
            "no_abstract_system",
            "the envelope is a controlled invariant set computed from the data, with no "
            "abstract system",
        ),
    )  # fmt: skip


def _envelope_applies(b):
    why = _needs("safety", "jacobian", "bounded")(b)
    if why:
        return why
    if not hasattr(b.sets.get("U"), "lo"):
        # boxes between data points of different inputs get an input interval, and the
        # envelope's controller may answer with a point between them (not an input)
        return "needs a box input set (the envelope interpolates between data inputs)"
    return None


@register(
    "ddma.embedding_envelope",
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.embedding_envelope"],
    task="invariant_set",
    applies=_envelope_applies,
    sources=[Citation(EMBED, "Props. 1-3, Prop. 6, Sec. 6.2")],
    description="gridless safe envelope from monotone embeddings (union of invariant boxes)",
)
def _emb_env(b, ctx):
    from ..methods.invariance import embedding_envelope

    k = knowledge(b)
    n = b.n_x
    X, U, Xn = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("envelope_points", 2000)))
    S = safe_box(b)
    env = embedding_envelope(
        X, Xn, U, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:],
        k.w_lo, k.w_hi, x_lo=S.lo, x_hi=S.hi,
    )  # fmt: skip
    disturbed = bool(np.any(k.w_lo != 0) or np.any(k.w_hi != 0))
    g = _summary(env.guarantee)  # no relation: no abstraction is built (M1 review, H4)
    notes = ()
    if disturbed:
        notes = (
            "robust version with disturbances: a ddma extension of the source, which has none "
            "(new, unproven, R-0018)",
        )
    n = {"n_samples": len(X), "representation_size": env.n_boxes}
    rec = NoRecord(
        "no_abstract_system",
        "the envelope is a union of invariant boxes computed from the data, with no abstract "
        "system",
    )
    return Outcome(g, env, n, "boxes", notes, record=rec)
