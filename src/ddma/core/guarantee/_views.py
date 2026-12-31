"""Core views of the existing ddma classes (roadmap M1.1): the guarantee of a model, of a
controller and of an envelope, and the record view of a SymbolicAbstraction.

Nothing here computes a number: each builder reads what the existing objects already hold
and wraps it in the core records, so no existing result changes.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..._deprecation import N_W_PAIRS_REMOVED, removed_keywords, renamed_keywords
from ..geometry.sets import Box, FiniteSet, IndexSet
from ..relation.relations import CellInputs, CellMembership, Equal, Identity, Relation, SameInput
from ..system.systems import DataDrivenSystem, GridFiniteSystem, UnknownSystem, with_output
from ..system.timedomain import Uncertainty
from .abstractions import Abstraction, Method, compose
from .guarantees import (
    Assumption,
    Citation,
    CostBound,
    Guarantee,
    ModelContainment,
    RelationHolds,
    SpecificationSatisfied,
)

TAC = "makdesi2024datadriven"
THESIS = "makdesi2023thesis"
SYNTH = "makdesi2026synthesis"
EMBED = "makdesi2026embeddings"
TABUADA = "tabuada2009verification"
SUN2014 = "sun2014efficient"
BELTA = "belta2017formal"
REISSIG2019 = "reissig2019symbolic"

#: thesis locations of the five bounded-derivative approaches (as in ddma.comparison)
BDM_SOURCES = {
    "two_matrix": "Sec. 3.1.1, Prop. 9",
    "all_matrix": "Sec. 3.1.1, Prop. 9, Remark 5",
    "lin_mono": "Sec. 3.1.1, Prop. 9, Remark 5, eqs. (3.6)-(3.7)",
    "growth": "Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.26)-(3.27)",
    "lin_growth": "Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.24)-(3.25)",
}


def _arr(v):
    return None if v is None else np.asarray(v, dtype=float)


def _disturbance(model) -> Assumption:
    return Assumption(
        "disturbance_bounds",
        "w in W = [w_lo, w_hi] at every step",
        parameters={"w_lo": _arr(model.w_lo), "w_hi": _arr(model.w_hi)},
    )


def _reading_errors(model) -> dict:
    """The error boxes of the readings a model was learned from, by name; {} for exact data."""
    boxes = {k: getattr(model, k, None) for k in ("v_error", "z_error", "r_error")}
    return {k: b for k, b in boxes.items() if b is not None}


def _reading_assumption(model) -> tuple:
    """The assumption on the sensor of a model learned from readings (R-0206), or ()."""
    boxes = _reading_errors(model)
    if not boxes:
        return ()
    par = {f"{k}_{s}": _arr(b[i]) for k, b in boxes.items() for i, s in enumerate(("lo", "hi"))}
    text = "every recorded value is the true one plus an error inside the given box"
    if "v_error" in boxes:
        text += (
            "; the derivative bounds hold between the true points too, also where one lies "
            "outside the partitioned box"
        )
    return (
        Assumption(
            "reading_error",
            text,
            parameters=par,
        ),
    )


def _change_assumption(model) -> tuple:
    """The assumption on how much a system that changes can differ between two dates (R-0248),
    or () for a model of a fixed system."""
    change = getattr(model, "change", None)
    if change is None:
        return ()
    return (
        Assumption(
            "change_limit",
            "f at two dates s and t differs by at most rho(s, t) at every measured state and "
            f"input: {change.describe()}; the slope bounds hold at every date of the "
            "period, W and g also at the date of every measurement",
            parameters={"change": change, "valid_dates": model.valid_dates},
        ),
    )


def default_model_assumptions(model) -> tuple:
    """The given assumptions a model was built with (origin ``"given"``)."""
    return _exact_data_assumptions(model) + _reading_assumption(model) + _change_assumption(model)


def _exact_data_assumptions(model) -> tuple:
    """The assumptions on the system (all of them when the data are exact)."""
    from ... import (
        BoundedDerivativeModel,
        GrowthMap,
        MinimalSimulatingMap,
        PartitionedSimulatingMap,
    )

    if isinstance(model, (MinimalSimulatingMap, PartitionedSimulatingMap)):
        return (
            Assumption(
                "monotone",
                "f is monotone in z with the sign pattern 'signs'",
                parameters={"signs": _arr(model.signs)},
            ),
            _disturbance(model),
        )
    if isinstance(model, BoundedDerivativeModel):
        low, high = model.slope_limits
        out = [
            Assumption(
                "jacobian_bounds",
                "A_lo <= df/dx <= A_hi and B_lo <= df/du <= B_hi on the partitioned box and "
                "between it and every data point",
                parameters={
                    "A_lo": _arr(low[:, : model.n_x]),
                    "A_hi": _arr(high[:, : model.n_x]),
                    "B_lo": _arr(low[:, model.n_x :]),
                    "B_hi": _arr(high[:, model.n_x :]),
                },
            ),  # fmt: skip
            _disturbance(model),
        ]
        full = list(range(model.partition.ndim))
        feats = (
            [list(map(int, f)) for f, _ in model.components]
            if model.components is not None
            else [list(map(int, f)) for f, _, _, _ in model.groups]
        )
        if any(f != full for f in feats):
            out.append(
                Assumption(
                    "sparsity",
                    "output i of f depends only on the coordinates features[i]",
                    parameters={"features": feats},
                )
            )
        if model.g is not None or model.g_bounds is not None:
            out.append(
                Assumption("known_part", "g is known and g_bounds encloses g on every cell pair")
            )
        return tuple(out)
    if isinstance(model, GrowthMap):
        return (
            Assumption(
                "jacobian_bounds",
                "J_lo <= df/dz <= J_hi on the partitioned box and between it and every data point",
                parameters={"J_lo": _arr(model.J_lo), "J_hi": _arr(model.J_hi)},
            ),
            _disturbance(model),
        )
    raise TypeError(f"no default assumptions for {type(model).__name__}")


def model_source(model) -> Citation:
    """Where the model's containment is proven."""
    from ... import BoundedDerivativeModel, GrowthMap, MinimalSimulatingMap

    if isinstance(model, MinimalSimulatingMap):
        return Citation(TAC, "Thm. 1")
    if isinstance(model, BoundedDerivativeModel):
        return Citation(THESIS, BDM_SOURCES.get(model.method, "Sec. 3.1"))
    if isinstance(model, GrowthMap):
        return Citation(THESIS, "Sec. 3.1, Prop. 7; Sec. 3.1.2, Prop. 10")
    return Citation(TAC, "Thm. 2")


#: data read by a sensor with a bounded error (theory register R-0206)
READING_ERROR_SOURCE = Citation(
    "jin2022datadriven", "Thm. 1, eqs. (3), (11): states and values read with an error"
)

#: old measurements of a changing system count with a margin (linear systems; R-0248)
CHANGE_SOURCE = Citation(
    "bujarbaruah2019adaptive", "Assumption 1, eq. (6): a margin that grows with the age of the data"
)

#: note on a result applied in flipped coordinates (theory register R-0019)
SIGN_FLIPS = (
    "sign pattern other than +1: the source's result is applied after the change of "
    "variables z'_j = s_ij z_j (R-0019)"
)
#: where the change of variables is published
SIGN_FLIPS_SOURCE = Citation(THESIS, "Sec. 2.4")
#: note on an envelope in flipped coordinates (theory register R-0022)
ORTHANT_FLIPS = (
    "new, unproven (R-0022): a system monotone with respect to an orthant, by the diagonal "
    "change of coordinates of states and inputs"
)


def _flipped(*signs) -> bool:
    """True when a sign pattern has an entry other than +1 (a decreasing dependence -1 or
    no dependence 0), so the change of variables of R-0019 is used."""
    return any(s is not None and bool(np.any(np.asarray(s) != 1)) for s in signs)


def model_guarantee(model) -> Guarantee:
    """:class:`ModelContainment` for one of the four models.

    The assumptions are ``model.assumption_records`` when set (for example the estimated
    ones of :func:`estimated_bounds_assumptions`), else the given ones the model was built
    with. A monotone model with a sign other than +1 also cites the change of variables of
    R-0019 (thesis Sec. 2.4).
    """
    recs = getattr(model, "assumption_records", None)
    if recs is None:
        assumptions = default_model_assumptions(model)
    else:
        assumptions = tuple(recs) + _reading_assumption(model) + _change_assumption(model)
    basis = getattr(model, "data_basis", None)
    ids = model_results(model) if recs is None else ()
    sources = (model_source(model),)
    errors = _reading_errors(model)
    if errors:
        if "v_error" in errors:  # the source needs slope bounds; monotone maps: R-0206 alone
            sources += (READING_ERROR_SOURCE,)
        ids += ("R-0206",)
    dates = getattr(model, "valid_dates", None)
    if dates is not None:
        sources += (CHANGE_SOURCE,)
        ids += ("R-0248",)
    if _flipped(getattr(model, "signs", None)):
        return Guarantee(
            ModelContainment(),
            assumptions=assumptions,
            sources=(*sources, SIGN_FLIPS_SOURCE),
            note=SIGN_FLIPS,
            results=ids + ("R-0019",),
            data=basis,
        )
    return Guarantee(
        ModelContainment(),
        assumptions=assumptions,
        sources=sources,
        results=ids,
        data=basis,
        dates=dates,
    )


def model_results(model) -> tuple:
    """Theory-register IDs of the model's containment result: R-0023 (TAC 2024, Thm. 1) for
    the minimal simulating map, R-0024 (Thm. 2) for the partitioned one; the thesis models
    have no ID yet. Not cited when ``assumption_records`` replace the model's own
    assumptions (monotone f, known W), which those results need."""
    from ... import MinimalSimulatingMap, PartitionedSimulatingMap

    if isinstance(model, MinimalSimulatingMap):
        return ("R-0023",)
    if isinstance(model, PartitionedSimulatingMap):
        return ("R-0024",)
    return ()


def _model_guarantee_of(model) -> Guarantee:
    """The model's guarantee: one of the four models, else its own ``guarantee`` (a model
    of the M1.2 contract may carry one), else an unproven containment claim."""
    from ... import (
        BoundedDerivativeModel,
        GrowthMap,
        MinimalSimulatingMap,
        PartitionedSimulatingMap,
    )

    known = (BoundedDerivativeModel, GrowthMap, MinimalSimulatingMap, PartitionedSimulatingMap)
    if isinstance(model, known):
        return model_guarantee(model)
    g = getattr(model, "guarantee", None)
    if isinstance(g, Guarantee):
        return g
    from ..system.statespace import LinearSystem

    if isinstance(model, LinearSystem):
        return Guarantee(
            ModelContainment(),
            sources=(Citation(BELTA, "App. A.3, Eq. (A.4)"),),
            note="successor box of a linear system over a box: the image of a box under "
            "an affine map is the hull of the vertex images, so each coordinate ranges over "
            "centre +- |A| r_x + |B| r_u + |E| r_w [elementary; degenerate or unbounded "
            "boxes by the same coordinate-wise argument]; rounding is not directed",
        )
    return Guarantee(
        ModelContainment(),
        status="new_unproven",
        note=f"user model {type(model).__name__}: ddma does not know why its successor sets "
        "contain every true successor",
    )


@removed_keywords(n_w_pairs=N_W_PAIRS_REMOVED)
@renamed_keywords(a_lo="J_lo", a_hi="J_hi")
def estimated_bounds_assumptions(n_scenarios: int, beta: float, m: int, J_lo, J_hi, w) -> tuple:
    """Assumption records for bounds from :func:`ddma.estimate_derivative_bounds`.

    TAC 2024, Prop. 9: with probability at least :math:`1 - \\beta` over the data, a fresh pair
    of independent samples satisfies the growth inequality (31) of the estimated bounds with
    probability at least :math:`\\beta^{1/N}`. ``n_scenarios`` is :math:`N`, the number of
    independent pairs of the second step: :math:`\\lfloor K''/2 \\rfloor` for
    :func:`ddma.estimate_derivative_bounds` (``full_output=True`` returns it), not the number
    of pairs drawn. The extra pairs ddma adds keep the statement [elementary]: they can only
    raise the disturbance bound, which can only lower the violation level (theory register
    R-0008). The statement is per output, so ``m``
    outputs give :math:`1 - m\\beta` by the union bound, and the violation level of all
    outputs together is at most :math:`\\zeta = m (1 - \\beta^{1/N})` by the same bound.
    It assumes independent, identically distributed data points. It does not say that the
    bounds hold everywhere, so the record is uncertified and a worst-case result built on it
    is conditional.
    """
    N = int(n_scenarios)
    if N < 1:
        raise ValueError("n_scenarios must be at least 1")
    conf = max(0.0, 1.0 - m * float(beta))
    return (
        Assumption(
            "growth_inequality",
            "a fresh pair of independent samples satisfies the growth inequality (31) of the "
            "estimated Jacobian and disturbance bounds",
            origin="estimated",
            parameters={
                "J_lo": _arr(J_lo),
                "J_hi": _arr(J_hi),
                "w": _arr(w),
                "n_scenarios": N,
                "beta": float(beta),
            },  # fmt: skip
            certified=False,
            confidence=conf,
            violation=min(1.0, m * (1.0 - float(beta) ** (1.0 / N))),
            source=Citation(TAC, "Prop. 9"),
            results=("R-0008",),
        ),
    )


def _sys_box(partition) -> Box:
    return Box(partition.lo, partition.hi)


def _input_space(partition):
    """The concrete input set behind an input partition: its box for a rectangular
    partition, the finite set itself for a finite point partition (roadmap M1.3), and for
    another partition with point cells the finite set of its points (M1 review D6)."""
    finite = getattr(partition, "set", None)
    if isinstance(finite, FiniteSet):
        return finite
    from ... import RectangularPartition

    if isinstance(partition, RectangularPartition):
        return _sys_box(partition)
    lo, _ = partition.cell_boxes(np.arange(partition.n_cells))
    return FiniteSet(lo)


#: notes on a guarantee whose abstraction has a finite input set (roadmap M1.3): grid map
FINITE_INPUTS = (
    "new, unproven (R-0011): abstraction with a finite set of input points; T_sys and "
    "T_data have input set U"
)
#: ... and a model of the contract (no grid is read)
FINITE_INPUTS_MODEL = (
    "new, unproven (R-0011): abstraction with a finite set of input points; T_sys has input set U"
)
#: note on a guarantee with an assumption box (assume-guarantee contract)
ASSUMPTION_BOX = (
    "new, unproven (R-0017): guarantee with an assumption box; successors are clipped to "
    "the box, so Delta_symb is not (4.13) and thesis Thm. 3 does not apply as stated "
    "(ADHS 2021 only applies it)"
)

#: note on a guarantee with a projection box (successors projected onto the box)
PROJECTION_BOX = (
    "[elementary] successors are projected onto the projection box (componentwise clip p): "
    "Delta_symb is built from the clipped successor boxes, which contain p(f(x, u, w)) "
    "because p is monotone in each coordinate, so the relation holds with the projected "
    "system p o f, not with f (lifting to f needs a further argument, e.g. R-0025 for "
    "monotone systems and lower-closed specifications)"
)


def default_concrete_system(abs_) -> UnknownSystem:
    """:math:`T_{sys}` from what the abstraction knows: X and U boxes, W from the model.

    With a ``projection`` box on the abstraction the record is named ``"T_sys projected"``:
    the relation is then with the projected system :math:`p \\circ f` (see
    :data:`PROJECTION_BOX`), not with :math:`f`.

    When the model is itself a system record (for example a :class:`LinearSystem`, which
    has no ``w_lo``), its own ``disturbance`` is :math:`T_{sys}`'s (M1 review C16): then W is
    the model's disturbance input (entering through E for a linear system), not an additive
    set on the state."""
    m = abs_.sim_map
    w = None
    name = "T_sys" if getattr(abs_, "projection", None) is None else "T_sys projected"
    if hasattr(m, "state_space") and hasattr(m, "disturbance"):
        return UnknownSystem(
            _sys_box(abs_.X), _input_space(abs_.U), disturbance=m.disturbance, name=name
        )
    w_lo, w_hi = getattr(m, "w_lo", None), getattr(m, "w_hi", None)
    if w_lo is None and getattr(m, "d_lo", None) is not None:
        # a user model with the names used before roadmap M1.6
        warnings.warn(
            "model attributes 'd_lo', 'd_hi' are deprecated, use 'w_lo', 'w_hi'; see the "
            "notation table of the Concepts page (roadmap M1.6)",
            DeprecationWarning,
            stacklevel=2,
        )
        w_lo, w_hi = m.d_lo, m.d_hi
    if w_lo is not None:
        lo = np.broadcast_to(np.asarray(w_lo, float), (abs_.X.ndim,))
        hi = np.broadcast_to(np.asarray(w_hi, float), (abs_.X.ndim,))
        w = Uncertainty(support=Box(lo, hi))
    return UnknownSystem(_sys_box(abs_.X), _input_space(abs_.U), disturbance=w, name=name)


def _environment(abs_) -> Assumption:
    a_lo, a_hi, _, _ = abs_._assumption
    return Assumption(
        "environment",
        "the state stays in the assumption box (assume-guarantee contract, ADHS 2021); not "
        "checked by ddma",
        parameters={"lo": a_lo, "hi": a_hi},
        certified=False,
        source=Citation("makdesi2021efficient"),
    )


def symbolic_as_abstraction(abs_, system=None, model_guarantee_=None) -> Abstraction:
    """The chain :math:`T_{symb} \\preceq_{AS} T_{data} \\preceq_{AS} T_{sys}` of thesis
    Thm. 3 for a :class:`ddma.SymbolicAbstraction` (see its ``as_abstraction``)."""
    X, U = abs_.X, abs_.U
    Q = IndexSet(X.n_cells)
    locate = CellMembership(X).abstract_state
    sys = default_concrete_system(abs_) if system is None else system
    sys_q = with_output(sys, Q, locate)
    g_model = _model_guarantee_of(abs_.sim_map) if model_guarantee_ is None else model_guarantee_
    t_symb = GridFiniteSystem(abstraction=abs_)
    cells = Relation(
        "alternating_simulation",
        "abstract",
        Equal(),
        witness=CellMembership(X),
        interface=CellInputs(U),
        two_sided=False,
    )
    projected = getattr(abs_, "projection", None) is not None
    env = (_environment(abs_),) if abs_._assumption is not None and not projected else ()
    symb_method = Method("ddma.SymbolicAbstraction", (Citation(THESIS, "Eq. 4.12, 4.13"),))

    if abs_._is_model or projected:
        # with a projection box: one step to the projected system p o f, as the clipped
        # boxes enclose p o f but not f, so there is no identity step to T_data (math
        # review of R-0025, 2026-12-07)
        # model with successor_bounds (e.g. BoundedDerivativeModel) or of the M1.2 model
        # contract (successor_box, or an interval map such as the minimal simulating map):
        # no T_data from a partitioned simulating map; the first part of the proof of
        # thesis Thm. 3 uses containment only
        extra = ()
        if not abs_._is_model or (abs_._box_dyn is not None and abs_._box_dyn is not abs_.sim_map):
            # an interval map combined with features and g here (MapDynamics)
            if abs_.features != list(range(X.ndim + U.ndim)):
                extra += (
                    Assumption(
                        "sparsity",
                        "f depends only on the (x, u) coordinates 'features'",
                        parameters={"features": list(map(int, abs_.features))},
                    ),
                )
            if abs_._g_bounds is not None:
                extra += (
                    Assumption("known_part", "g_bounds encloses g on every cell pair (4.11)"),
                )
        if abs_._is_model:
            notes = [
                "new, unproven (R-0010): a model of the successor-box contract gives "
                "T_symb <=_AS T_sys directly"
            ]
            results = ["R-0010"]
        else:
            # a grid map clipped by the projection: the first part of the proof of thesis
            # Thm. 3, with p o (f + W) enclosed by the clipped boxes of the map (+ g)
            from ... import PartitionedSimulatingMap

            notes = []
            if not isinstance(abs_.sim_map, PartitionedSimulatingMap):
                notes.append(
                    "[elementary] the map is not a partitioned simulating map; the proofs of "
                    "thesis Prop. 15 and Thm. 3 only use that it contains f + W and is "
                    "constant on the cells"
                )
            results = ["R-0002"]
        if not abs_._grid_inputs:
            notes.append(FINITE_INPUTS_MODEL)
            results.append("R-0011")
        if env:
            notes.append(ASSUMPTION_BOX)
            results.append("R-0017")
        if projected:
            notes.append(PROJECTION_BOX)
        g = Guarantee(
            RelationHolds(cells),
            assumptions=env + extra,
            sources=(Citation(THESIS, "Thm. 3, first part of the proof (adapted)"),),
            status="new_unproven",
            depends_on=(g_model,),
            note="; ".join(notes),
            results=tuple(results),
        )
        return Abstraction(sys_q, t_symb, cells, (g,), symb_method)

    g_known = abs_._g_bounds is not None
    # S already contains the disturbance (Delta_data = S + g, thesis Eq. 4.9): no w here
    t_data = DataDrivenSystem(
        _sys_box(X), _input_space(U), model=abs_.sim_map, g_bounds=abs_._g_bounds,
        output_space=Q, output_map=locate, name="T_data",
    )  # fmt: skip
    from ... import PartitionedSimulatingMap

    # Thm. 3 is stated for a simulating map S = sigma o phi of the thesis; other grid maps
    # are an adaptation of its proof, and an assumption box clips Delta_symb, which is then
    # no longer (4.13): both are marked new and unproven
    is_psm = isinstance(abs_.sim_map, PartitionedSimulatingMap)
    adapted = None if is_psm else (
        "[elementary] the map is not a partitioned simulating map; the proofs of thesis "
        "Prop. 15 and Thm. 3 only use that it contains f + W and is constant on the cells"
    )  # fmt: skip
    ident = Relation(
        "alternating_simulation", "abstract", Equal(), witness=Identity(), interface=SameInput()
    )
    g1 = Guarantee(
        RelationHolds(ident),
        sources=(Citation(THESIS, "Prop. 15"),),
        depends_on=(g_model,),
        status=None if is_psm else "new_unproven",
        note=adapted or "",
        results=("R-0001",),
    )
    step1 = Abstraction(
        sys_q, t_data, ident, (g1,),
        Method("ddma.DataDrivenSystem", (Citation(THESIS, "Eq. 4.8, 4.9"),)),
    )  # fmt: skip
    # Thm. 3, item 2: bisimulation when g = 0, S = sigma o phi on this grid (a partitioned
    # simulating map is; other grid maps are not claimed here), no assumption box (which
    # clips successors), no empty sigma(q, p) (the code disables such pairs, (4.12)
    # enables them, and the proof of item 2 needs (4.12)), and input cells of the grid (a
    # finite input set is not claimed two-sided)
    two_sided = (
        is_psm
        and abs_._grid_inputs
        and not g_known
        and abs_._assumption is None
        and bool(np.all(abs_.sim_map.lower <= abs_.sim_map.upper))
    )
    if two_sided:
        cells = Relation(
            "alternating_simulation", "abstract", Equal(), witness=CellMembership(X),
            interface=CellInputs(U), two_sided=True,
        )  # fmt: skip
    extra = ()
    if abs_.features != list(range(X.ndim + U.ndim)):
        extra = (
            Assumption(
                "sparsity",
                "f depends only on the (x, u) coordinates 'features'",
                parameters={"features": list(map(int, abs_.features))},
            ),
        )
    if g_known:
        extra += (Assumption("known_part", "g_bounds encloses g on every cell pair (4.11)"),)
    notes = [n for n in (adapted,) if n]
    results = ["R-0002"]
    if not abs_._grid_inputs:
        notes.append(FINITE_INPUTS)
        results.append("R-0011")
    if env:
        notes.append(ASSUMPTION_BOX)
        results.append("R-0017")
    g2 = Guarantee(
        RelationHolds(cells),
        assumptions=env + extra,
        sources=(
            Citation(
                THESIS,
                "Thm. 3"
                + (", item 2" if two_sided else ", item 1")
                + ("" if abs_._grid_inputs else " (proof adapted)"),
            ),
        ),
        status="new_unproven" if notes else None,
        note="; ".join(notes),
        results=tuple(results),
    )
    step2 = Abstraction(t_data, t_symb, cells, (g2,), symb_method)
    return compose(step1, step2)


def controller_guarantee(ctrl, model_guarantee_=None) -> Guarantee | None:
    """:class:`SpecificationSatisfied` for a :class:`ddma.Controller`, depending on the
    guarantee of its abstraction's relation.

    The rest is about data-driven abstractions and grids in a frame. On any other grid (the
    builders for known systems) it is the guarantee of :func:`ddma.core.cell_controller_guarantee`,
    None when nothing is known for a controller that only reads the cell of the state.

    The controller is static: it applies an allowed input cell of the cell :math:`q(x)` of
    the state. The proof of thesis Thm. 3 (third condition) holds for every :math:`u` in
    :math:`U_p`, so every such input is enabled and its successors lie in cells of
    :math:`\\Delta_{symb}(q, p)`; with thesis Def. 12 this keeps a safety controller's domain
    invariant by induction [elementary, as in the proof of thesis Thm. 4]. A reach-avoid
    controller: the fixed point of Tabuada 2009, Thm. 6.10 with no input enabled at avoid
    cells gives the value :math:`v(q)` (steps to the target); the allowed input cells lead
    only to cells of smaller value, and by the proofs of thesis Thm. 3 and Prop. 15 this holds
    for every :math:`u \\in U_p` on the real system, so the value decreases along every
    real trajectory and no avoid cell is entered [elementary] (theory register R-0006)."""
    if getattr(ctrl.abstraction, "frame", None) is not None:
        # a grid in a linear frame carries its own record (R-0056)
        if model_guarantee_ is not None:
            raise ValueError("a frame abstraction carries its own model guarantee")
        chain = ctrl.abstraction.as_abstraction()
    elif hasattr(ctrl.abstraction, "sim_map"):  # data-driven chain (thesis Thm. 3)
        chain = symbolic_as_abstraction(ctrl.abstraction, model_guarantee_=model_guarantee_)
    else:  # a grid abstraction with its own feedback refinement relation
        if model_guarantee_ is not None:
            raise ValueError("this abstraction carries its own guarantee")
        return _grid_controller_guarantee(ctrl)
    spec = getattr(ctrl, "specification", None) or (
        "safety" if ctrl.value is None else "reach_avoid"
    )
    note = (
        "static refinement through the cell q(x): any u in an allowed input cell of the cell "
        "of x; the proof of thesis Thm. 3 (third condition) holds for every u in U_p, so every "
        "such u is enabled and its successors lie in cells of Delta_symb(q, p) [elementary]"
    )
    facts = tuple(getattr(ctrl, "progress", ()) or ())
    assumptions = ()
    if spec == "safety":
        synth, status, results = Citation(THESIS, "Def. 12, Algorithm 2"), None, ("R-0005",)
    elif facts:
        from ..goal.progress import progress_assumptions

        synth, status = Citation(SUN2014, "Algorithm 1, adapted to sets of inputs"), None
        assumptions = progress_assumptions(facts)
        note += (
            "; reach-avoid under progress facts: avoid cells are never won; along a run under "
            "the allowed inputs the rank (round in which a cell was won, not a number of "
            "steps) never grows and stays the same only inside the cells of one fact with that "
            "fact's inputs, which the fact excludes for concrete runs (R-0061, new)"
        )
        results = ("R-0006", "R-0061")
    else:
        synth, status = Citation(TABUADA, "Thm. 6.10, avoid states removed"), None
        note += (
            "; reach-avoid: avoid cells have no enabled input, and the value (steps to the "
            "target) decreases along every real trajectory [elementary]"
        )
        results = ("R-0006",)
    return Guarantee(
        SpecificationSatisfied(spec),
        assumptions=assumptions,
        sources=(Citation(THESIS, "Thm. 3 and its proof"), Citation(TABUADA, "Prop. 8.7"), synth),
        depends_on=chain.guarantees,
        status=status,
        note=note,
        results=("R-0001", "R-0002") + results,
    )


def _grid_controller_guarantee(ctrl) -> Guarantee | None:
    """:func:`controller_guarantee` on an abstraction with its own relation."""
    from ..goal.progress import progress_assumptions
    from ..relation.goals import cell_controller_guarantee

    safety = ctrl.value is None
    facts = tuple(getattr(ctrl, "progress", ()) or ())
    note = "static controller: any allowed input of the cell of the state [elementary]"
    if safety:
        synth = Citation(TABUADA, "Thm. 6.6")
    elif facts:
        synth = Citation(SUN2014, "Algorithm 1, adapted to sets of inputs")
        note += "; reach-avoid under progress facts, so a rank and not a number of steps (R-0061)"
    else:
        synth = Citation(TABUADA, "Thm. 6.10, avoid states removed")
    return cell_controller_guarantee(
        "safety" if safety else "reach_avoid",
        getattr(ctrl, "specification", None) or ("safety" if safety else "reach_avoid"),
        ctrl.abstraction,
        sources=(synth,),
        assumptions=progress_assumptions(facts) if facts else (),
        results=("R-0061",) if facts else (),
        note=note,
    )[1]


def cost_controller_guarantee(ctrl, model_guarantee_=None) -> Guarantee:
    """:class:`CostBound` (upper) for a :class:`ddma.synthesis.optimal.CostController`,
    depending on the guarantee of its abstraction's relation.

    The cells and input cells give, for every :math:`x \\in X_q` and every :math:`u` in an
    enabled input cell :math:`U_p`, successors in cells of :math:`\\Delta(q, p)` (the
    argument of :func:`controller_guarantee`). With abstract costs that bound the concrete
    ones over the cell, the input cell and the successor cell (`reissig2019symbolic`,
    Prop. VI.2 (ii)-(iii), with the input cell in place of one input), the abstract value
    bounds the closed-loop cost (`reissig2019symbolic`, Thm. V.6, VI.4: R-0067; the input
    cells: R-0068, new). The controller stops within :math:`|Q|` steps: the successors of a
    chosen input were settled earlier by Algorithm 1 (Thm. VII.3)."""
    if getattr(ctrl.abstraction, "frame", None) is not None:
        if model_guarantee_ is not None:
            raise ValueError("a frame abstraction carries its own model guarantee")
        chain = ctrl.abstraction.as_abstraction()
        results = ("R-0067", "R-0068")
    elif hasattr(ctrl.abstraction, "sim_map"):  # data-driven chain (thesis Thm. 3)
        chain = symbolic_as_abstraction(ctrl.abstraction, model_guarantee_=model_guarantee_)
        results = ("R-0001", "R-0002", "R-0067", "R-0068")
    else:  # a grid abstraction with its own feedback refinement relation
        if model_guarantee_ is not None:
            raise ValueError("this abstraction carries its own guarantee")
        chain = ctrl.abstraction.as_abstraction()
        # cells cover a domain only and pairs may be disabled, so the source's strict
        # relation on a cover (Def. V.3, VI.1) is not given as stated: R-0068 (H1) is used
        results = ("R-0067", "R-0068")
    costs = ctrl.costs
    origin = "" if costs is None else costs.origin
    assumptions = (
        Assumption(
            "cost_bounds",
            "abstract costs bound the concrete ones from above: l_f(q) >= l_f(x) for x in X_q "
            "and l(q, p, q(x+)) >= l(x, x+, u) for x in X_q, u in U_p, x+ in F(x, u) "
            "(R-0068 (H2)-(H3); implied by Prop. VI.2 (ii)-(iii))",
            origin="given",
            parameters={"origin": origin},
            certified=bool(costs is not None and costs.checked),
            source=Citation(REISSIG2019, "Prop. VI.2 (ii)-(iii)"),
        ),
    )
    if costs is not None and costs.masks:
        # a decision of ddma: the masks state the problem, as for ddma.reach_avoid, so they are
        # recorded (named) but not counted as unchecked numbers
        assumptions += (
            Assumption(
                "target_and_obstacle_cells",
                "the target mask marks only cells that lie inside the target set and the avoid "
                "mask every cell that meets an obstacle (as for ddma.reach_avoid; masks are not "
                "checked against sets)",
                origin="given",
            ),
        )
    note = (
        "static refinement through the cell q(x): any u in the chosen input cell, or stop; "
        "cell property of the abstraction with any u of the input cell and cost bounds over "
        "cell, input cell and successor cell (R-0068, new); adapts Thm. V.6, VI.4 and VII.3 of "
        "reissig2019symbolic (R-0067)"
    )
    return Guarantee(
        CostBound(ctrl.problem, "upper"),
        assumptions=assumptions,
        sources=(
            Citation(REISSIG2019, "Def. V.3, Thm. V.6, Prop. VI.2, Thm. VI.4"),
            Citation(REISSIG2019, "Algorithm 1, Thm. VII.3"),
        ),
        depends_on=chain.guarantees,
        note=note,
        results=results,
    )


def monotone_envelope_guarantee(env) -> Guarantee:
    """``SpecificationSatisfied("safety")`` of a :class:`ddma.MonotoneEnvelope` (IFAC 2026
    controlled invariant sets, Thm. 1 with Prop. 3): from any state of the envelope, its
    inputs keep the system in the envelope and so in the safe set. With a sign other than
    +1 the source's result is applied in flipped coordinates, new, unproven (R-0022)."""
    flipped = _flipped(env.state_signs, env.input_signs)
    return Guarantee(
        SpecificationSatisfied("safety"),
        assumptions=(
            Assumption(
                "monotone",
                "state_signs * f is monotone increasing in (state_signs * x, "
                "input_signs * u) (monotone with respect to an orthant)",
                parameters={
                    "state_signs": _arr(env.state_signs),
                    "input_signs": _arr(env.input_signs),
                    "u_lo": _arr(env.u_lo),
                    "u_hi": _arr(env.u_hi),
                },
            ),  # fmt: skip
            Assumption("disturbance_bounds", "w in W = [w_lo, w_hi] at every step"),
        ),
        sources=(Citation(SYNTH, "Thm. 1, Prop. 3"),),
        status="new_unproven" if flipped else None,
        note=ORTHANT_FLIPS if flipped else "",
        results=("R-0022",) if flipped else (),
    )


def box_envelope_guarantee(env) -> Guarantee:
    """``SpecificationSatisfied("safety")`` of a :class:`ddma.BoxEnvelope` (IFAC 2026
    embeddings): a union of controlled invariant boxes inside the safe set.

    With a disturbance this is a ddma extension of the source, which has none: then the
    guarantee is new and unproven (R-0018)."""
    disturbed = bool(getattr(env, "disturbed", False))
    assumptions = (Assumption("jacobian_bounds", "J_lo <= df/d(x, u) <= J_hi"),)
    if disturbed:
        assumptions += (Assumption("disturbance_bounds", "w in W = [w_lo, w_hi] at every step"),)
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=assumptions,
            status="new_unproven",
            note="new, unproven (R-0018): gridless envelopes with disturbances, a ddma "
            "extension of makdesi2026embeddings, Props. 1-3, Prop. 6, which has none",
            results=("R-0018",),
        )
    return Guarantee(
        SpecificationSatisfied("safety"),
        assumptions=assumptions,
        sources=(Citation(EMBED, "Props. 1-3, Prop. 6, Sec. 6.2"),),
    )


def lattice_as_abstraction(
    model, system, *, points, inputs, name: str, parameters=None, scale=None
) -> Abstraction:
    """The record of a lattice model (Pola-Girard-Tabuada 2008, Pola-Tabuada 2009,
    Girard-Pola-Tabuada 2010): an :class:`Abstraction` from ``system`` to the model as a
    :class:`~ddma.core.FiniteTransitionSystem` whose state ``q`` outputs its lattice point
    (``points[q]``), with the model's relation and guarantee (``model.guarantee``, claim
    ``RelationHolds``). The record holds a copy of both with the input interface set to the
    caller's ``inputs`` (the model's relation carries its witness and an interface on the
    model's own inputs); assumptions, sources and status are the model's.
    Nothing is recomputed.

    The relation is the model's (an approximate alternating simulation, symbolic model on
    the left, outputs compared by a distance) with the interface
    :class:`~ddma.core.InputPoints` ``(inputs)``: symbolic input ``p`` is answered by the
    concrete input ``inputs[p]``, which is how the models are built (the step map is
    evaluated at ``inputs[p]``); a dwell-counter model keeps its
    :class:`~ddma.core.StateInputPoints` (state :math:`(q, p, i)` applies ``inputs[p]``).
    ``scale``: the model's coordinates are :math:`z = S^{-1}x`
    (Pola-Tabuada model in a weighted infinity norm); the concrete outputs are then
    :math:`S^{-1}x` (:class:`~ddma.core.ScaledOutput`) on the scaled state box.

    ``system``: the concrete discrete-time system (for a sampled continuous-time system,
    its sampled record, as the relation is between the symbolic model and the sampled
    system; with piecewise-constant inputs this is a smaller system than the source's
    system with measurable input curves, for which the relation still holds); its output
    must be the state. It must be the system the model was built from (the same step map,
    sampling period and disturbance bound): this is the caller's claim and is not checked.
    Initial states: both sides keep their defaults (all states), and every lattice point is
    a concrete state at distance 0 from its own output, which gives condition 1 of
    Tabuada 2009, Def. 9.6 when the points lie in the concrete state set (checked through
    the output set). Raises ValueError otherwise, or when a lattice
    point lies outside the concrete output set or ``inputs`` has the wrong number of rows.
    """
    import dataclasses

    from ..relation.relations import InputPoints, StateInputPoints
    from ..system.systems import FiniteTransitionSystem, PointOutput, ScaledOutput, identity_output
    from ..system.timedomain import is_continuous_time

    if system is None:
        raise ValueError("a lattice model's record needs the concrete system record")
    if is_continuous_time(system.time):
        raise ValueError(
            "the lattice model is related to the sampled system: pass a discrete-time record "
            "(for example system.discretize(tau))"
        )
    if getattr(system, "output_map", identity_output) is not identity_output:
        raise ValueError(
            "the lattice relation compares states: the system's output must be the state"
        )
    concrete = system
    if scale is not None and not np.all(np.asarray(scale, float) == 1.0):
        X = system.state_space
        s = np.asarray(scale, float).reshape(-1)
        concrete = with_output(
            system, Box(np.asarray(X.lo, float) / s, np.asarray(X.hi, float) / s),
            ScaledOutput(s),
        )  # fmt: skip
    Y = concrete.output_space
    pts = np.atleast_2d(np.asarray(points, float))
    lo, hi = getattr(Y, "lo", None), getattr(Y, "hi", None)
    if lo is not None and hi is not None:
        # the lattice builders keep end points up to 1e-9 of a spacing outside the box
        # (rounding of the index range); the same relative slack is allowed here
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        tol = 1e-8 * np.maximum(hi - lo, 1.0)
        inside = np.all((pts >= lo - tol) & (pts <= hi + tol))
    elif hasattr(Y, "contains"):
        inside = np.all(Y.contains(pts))
    else:
        inside = True
    if not bool(inside):
        raise ValueError("some lattice points lie outside the concrete output set")
    g = model.guarantee
    inputs = np.asarray(inputs, float)
    abstract = FiniteTransitionSystem(
        model, output_space=Y, output_map=PointOutput(pts), time=system.time, name="T_symb"
    )
    n_in = len(abstract.input_space)
    if inputs.ndim == 1:
        inputs = inputs.reshape(n_in, -1) if inputs.size == n_in else inputs[None, :]
    if len(inputs) != n_in:
        raise ValueError(f"give one concrete input per symbolic input ({n_in})")
    old = g.claim.relation.interface
    if isinstance(old, StateInputPoints):  # the input is fixed by the state (GPT10 dwell)
        interface = StateInputPoints(inputs, old.which, old.per_point)
    else:
        interface = InputPoints(inputs)
    relation = dataclasses.replace(g.claim.relation, interface=interface)
    g = dataclasses.replace(g, claim=RelationHolds(relation))
    method = Method(name, tuple(g.sources), dict(parameters or {}))
    return Abstraction(concrete, abstract, relation, (g,), method)
