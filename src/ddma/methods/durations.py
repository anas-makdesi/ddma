"""Grid abstractions whose inputs choose how long to hold (Janssens, Banse, Calbert, Jungers,
CDC 2025, `janssens2025agile`; core change CR-7).

The abstract input is a pair :math:`(u, \\tau)`: an input point and a duration from a finite
set :math:`T`, chosen by the controller at every step (the source's eq. (7)). The
abstraction is the union over :math:`\\tau \\in T` of grid abstractions of the
time-:math:`\\tau` sampled systems on one grid (eq. (8)); "x lies in the cell" is a feedback
refinement relation from the system with durations (:func:`ddma.core.with_durations`) to it
(Thm. 1; theory register R-0073). Time to target is then the sum of the chosen durations: the
running cost of input :math:`(u, \\tau)` is :math:`\\tau` (the source's path-planning cost
:math:`c_1 = \\tau`, Sec. IV-B), and :func:`ddma.optimal_control` (Reissig and Rungger 2019,
Algorithm 1) gives the controller with the smallest proven worst-case time (the source's
Thm. 2, taken from Egidio, Lima and Jungers 2022, Thm. 1, is a cost transfer of the same kind
as `reissig2019symbolic`, Thm. V.6, which ddma uses: R-0067, R-0068).

- :func:`stack_durations` joins grid abstractions built on one grid, one per duration;
- :func:`build_duration_abstraction` builds them from a function ``make(tau)`` and joins them;
- :func:`clear_between_instants` keeps, for each duration, only the steps whose two ends keep
  the speed margin :math:`v\\tau/2` from the unsafe sets (R-0074, new), so a guarantee holds
  between the chosen instants too.

Not built (see ``docs/methods/janssens2025agile.md``): the source's data-driven variant
(Sec. IV-C), which the source itself says is not sound (Thm. 1 "no longer applies").
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..core import Assumption, Guarantee, SpecificationSatisfied
from ..core.finite_model.finite import ExplicitTransitions, as_finite
from ..core.system.durations import (
    DURATION_SOURCE,
    MOVE_MARGIN_RESULT,
    STACK_RESULT,
    Durations,
    StackedTransitions,
    keep_clear,
)
from .symbolic import FRR_SOURCE, GridAbstraction

__all__ = [
    "DurationGridAbstraction",
    "build_duration_abstraction",
    "clear_between_instants",
    "stack_durations",
]


class DurationGridAbstraction(GridAbstraction):
    """A grid abstraction whose abstract inputs are pairs :math:`(u, \\tau)`
    (:func:`stack_durations`).

    Besides the fields of :class:`~ddma.methods.symbolic.GridAbstraction`: ``durations`` (a
    :class:`ddma.core.Durations`), :attr:`input_durations` (the duration of each input;
    the last coordinate of every input point ``U.points``), ``parts`` (the grid abstractions
    it was joined from, one per duration, in the order of ``durations.values``) and
    ``between_samples`` (the guarantee that results hold between the chosen instants, set by
    :func:`clear_between_instants`; ``None`` otherwise).
    """

    durations: Durations = None
    parts: tuple = ()
    between_samples = None
    _part_assumptions: tuple = ()

    @property
    def input_durations(self) -> np.ndarray:
        """(|P|,): the duration :math:`\\tau` of each abstract input."""
        return np.asarray(self.U.points[:, -1], float)

    def method_parameters(self) -> dict:
        """Grid, inputs and durations, for :meth:`as_abstraction`."""
        out = super().method_parameters()
        out["durations"] = list(self.durations.values)
        return out

    @property
    def guarantee(self) -> Guarantee:
        """Feedback refinement from the system with durations to the abstraction
        (`janssens2025agile`, Thm. 1; R-0073), given the assumptions of every part (one
        growth bound or box image per duration). With :func:`clear_between_instants` the
        time scope says that results also hold between the chosen instants (R-0074, new)."""
        from ..core.system.timedomain import SampledFrom, TimeScope

        g0 = super().guarantee
        link = getattr(getattr(self.concrete, "time", None), "sampled_from", None)
        link = link if isinstance(link, SampledFrom) else None
        # "at the chosen instants" only when the concrete record says the steps are the
        # continuous-time system's values at those instants; otherwise plain steps
        kind = "chosen_instants" if link is not None and link.at_instants else "steps"
        between = self.between_samples if kind == "chosen_instants" else None
        scope = TimeScope(
            kind,
            None,
            link,
            between_samples=between,
            durations=self.durations.values,
        )
        # each part's own guarantee (assumptions, confidence, results, sources) is kept
        depends = tuple(p.guarantee for p in self.parts)
        results = (STACK_RESULT,)
        if between is not None:
            depends = depends + (between,)
            results = results + tuple(getattr(between, "results", ()))
        return Guarantee(
            g0.claim,
            tuple(self._part_assumptions) or g0.assumptions,
            sources=tuple(g0.sources) + (DURATION_SOURCE,),
            note=g0.note,
            depends_on=depends,
            results=tuple(dict.fromkeys(results)),
            time_scope=scope,
        )


def _same_grid(a, b) -> bool:
    if tuple(a.X.shape) != tuple(b.X.shape):
        return False
    ea, eb = getattr(a.X, "edges", None), getattr(b.X, "edges", None)
    if ea is not None and eb is not None:
        if any(not np.array_equal(x, y) for x, y in zip(ea, eb)):
            return False
    elif hasattr(a.X, "same_as") and hasattr(b.X, "same_as"):
        if (ea is None) != (eb is None) or not a.X.same_as(b.X):
            return False
    elif not (np.array_equal(a.X.lo, b.X.lo) and np.array_equal(a.X.hi, b.X.hi)):
        return False
    if tuple(a.periodic) != tuple(b.periodic):
        return False
    da, db = a.domain, b.domain
    if (da is None) != (db is None):
        return False
    return da is None or (np.array_equal(da.lo, db.lo) and np.array_equal(da.hi, db.hi))


def _kept_rows(part, keep):
    """``(enabled, ptr, idx)`` of the part with only the pairs of ``keep`` enabled."""
    T = as_finite(part)
    en = np.asarray(T.enabled_mask, bool)
    if keep is not None:
        en = en & np.asarray(keep, bool)
    ptr, idx = T.rows()
    ptr = np.asarray(ptr, np.int64)
    lens = np.where(en.ravel(), np.diff(ptr), 0)
    take = np.repeat(en.ravel(), np.diff(ptr))
    new_ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return en, new_ptr, np.asarray(idx, np.int64)[take]


def stack_durations(
    parts: Sequence,
    durations,
    *,
    keep: Sequence | None = None,
    system=None,
    method_name: str = "ddma.durations",
) -> DurationGridAbstraction:
    """Join grid abstractions of the time-:math:`\\tau` sampled systems, one per duration, on
    one grid, into the abstraction whose input :math:`(u, \\tau)` has the transitions of
    :math:`u` in the part of :math:`\\tau` (`janssens2025agile`, eqs. (7)-(8), Thm. 1;
    R-0073).

    - ``parts``: grid abstractions (:class:`~ddma.methods.symbolic.GridAbstraction` or a
      form of it) on the same grid (same cells, periodic axes and enabling domain), each
      related to its sampled system by "x lies in the cell"; ``parts[j]`` belongs to the
      duration ``durations[j]``.
    - ``durations``: the durations, numbers in the order of ``parts`` (the parts are then
      reordered by increasing duration), or a :class:`ddma.core.Durations`, whose values
      are sorted: ``parts`` must then be given in increasing order of duration. A part
      that knows its sampling period (``part.time.period``) is checked against its
      duration.
    - ``keep``: optional, per part an (|Q|, |P_j|) mask of the pairs to keep (for example
      from :func:`clear_between_instants`); the others are disabled, which keeps the
      relation a feedback refinement (`reissig2017feedback`, Def. V.2: its conditions
      quantify over enabled inputs only) [elementary].
    - ``system``: the concrete record, the system with durations
      (:func:`ddma.core.with_durations`); kept as the concrete side of
      :meth:`~ddma.methods.symbolic.GridAbstraction.as_abstraction`.

    The input points are the parts' points with the duration appended as a last
    coordinate. Each part keeps its own successor sets (exact rows are stored when a part
    has exact rows, unions of boxes, or a ``keep`` mask); data a subclass of
    ``GridAbstraction`` kept beside (fitted models, draws) stay on the parts
    (``result.parts``).
    """
    from .. import FinitePointPartition
    from ..core.relation.relations import CellInputs, Relation

    parts = list(parts)
    if isinstance(durations, Durations):  # its values are sorted: parts in that order
        vals, chooser = durations.values, durations.chooser
    else:
        vals, chooser = tuple(durations), "controller"
    vals = tuple(float(t) for t in vals)
    if len(vals) != len(parts) or not parts:
        raise ValueError("give one part per duration (at least one)")
    d = Durations(vals, chooser)
    d.require_built()
    order = np.argsort(vals, kind="stable")
    parts = [parts[i] for i in order]
    keep = None if keep is None else [keep[i] for i in order]
    vals = [vals[i] for i in order]
    for p, t in zip(parts, vals):
        period = getattr(getattr(p, "time", None), "period", None)
        if period is not None and not np.isclose(float(period), t, rtol=1e-12, atol=0.0):
            raise ValueError(
                f"a part sampled with period {float(period):g} is paired with duration {t:g}"
            )
    base = parts[0]
    for p in parts[1:]:
        if not _same_grid(base, p):
            raise ValueError("every part must be built on the same grid")
        if p.U.points.shape[1] != base.U.points.shape[1]:
            raise ValueError("every part must have input points of the same dimension")
    if any(getattr(p, "lazy", False) for p in parts):
        raise ValueError("lazy grid abstractions cannot be joined; build them eagerly")
    if keep is not None and len(keep) != len(parts):
        raise ValueError("give one keep mask per part")

    points = np.vstack(
        [np.hstack([p.U.points, np.full((p.n_inputs, 1), t)]) for p, t in zip(parts, vals)]
    )
    Up = FinitePointPartition(points)

    exact = keep is not None or any(
        p.succ_ptr is not None or p.parts_first is not None for p in parts
    )
    if exact:
        pieces = [_kept_rows(p, None if keep is None else keep[j]) for j, p in enumerate(parts)]
        en_parts = [e for e, _, _ in pieces]
        stacked = StackedTransitions(
            [ExplicitTransitions(e, ptr, idx, check=False) for e, ptr, idx in pieces]
        )
        succ_ptr, succ_idx = stacked.rows()
    else:
        en_parts = [np.asarray(p.enabled, bool) for p in parts]
        succ_ptr = succ_idx = None
    enabled = np.hstack(en_parts)
    first = last = None  # cells that form no grid have no index boxes
    if all(p.first is not None for p in parts):
        first = np.concatenate([p.first for p in parts], axis=1)
        last = np.concatenate([p.last for p in parts], axis=1)
    radius = (
        np.vstack([p.radius for p in parts]) if all(p.radius is not None for p in parts) else None
    )
    centres = (
        np.concatenate([p.centre_successors for p in parts], axis=1)
        if all(p.centre_successors is not None for p in parts)
        else None
    )
    w0 = base.relation.witness
    relation = Relation(
        "feedback_refinement", "concrete", None, witness=w0, interface=CellInputs(Up)
    )
    hows = "; ".join(f"tau = {t:g}: {p.how}" for p, t in zip(parts, vals))
    out = DurationGridAbstraction(
        base.X,
        Up,
        enabled,
        first,
        last,
        radius,
        centres,
        relation,
        base.assumption,
        f"durations {{{', '.join(f'{t:g}' for t in vals)}}} chosen with the input ({hows})",
        sources=tuple(dict.fromkeys(s for p in parts for s in (p._sources or (FRR_SOURCE,)))),
        note=base._note,
    )
    out.succ_ptr, out.succ_idx = succ_ptr, succ_idx
    out.periodic = tuple(base.periodic)
    out.domain = base.domain
    out.input_set = None
    out.durations = d
    out.parts = tuple(parts)
    out._part_assumptions = tuple(
        dict.fromkeys(a for p in parts for a in ((p.assumption,) if p.assumption else ()))
    )
    if all(p.radius_patterns is not None for p in parts):
        out.radius_patterns = np.concatenate([p.radius_patterns for p in parts], axis=1)
        out.radius_pattern = base.radius_pattern
    if system is not None:
        dt = getattr(system.time, "durations", None)
        if dt is None or tuple(dt) != tuple(d.values):
            raise ValueError(
                "the concrete record must be the system with these durations "
                "(ddma.core.with_durations)"
            )
        out.concrete = system
    out.time = None if system is None else system.time
    out.method_name = method_name
    return out


def build_duration_abstraction(
    make: Callable[[float], GridAbstraction],
    durations,
    *,
    keep: Callable | None = None,
    system=None,
    method_name: str = "ddma.durations",
) -> DurationGridAbstraction:
    """``stack_durations([make(t) for t in durations], durations, ...)``: ``make(tau)``
    builds the grid abstraction of the time-``tau`` sampled system (all on one grid), for
    example :func:`ddma.methods.symbolic.build_abstraction` with the growth bound of that
    duration. ``keep(part, tau)``: optional, the mask of pairs to keep in each part
    (:func:`clear_between_instants` gives such a rule)."""
    d = durations if isinstance(durations, Durations) else Durations(tuple(durations))
    d.require_built()
    parts = [make(float(t)) for t in d.values]
    masks = None if keep is None else [keep(p, float(t)) for p, t in zip(parts, d.values)]
    out = stack_durations(parts, d, keep=masks, system=system, method_name=method_name)
    finish = getattr(keep, "finish", None)
    return finish(out) if callable(finish) else out


def _cells_meeting(abst, S) -> np.ndarray:
    """Cells of ``abst`` (closed boxes) that meet the set ``S`` (a box, a union of boxes or
    an empty set)."""
    from ..core.geometry.sets import Box, EmptySet, UnionSet

    if isinstance(S, EmptySet):
        return np.zeros(abst.n_states, bool)
    boxes = [S] if isinstance(S, Box) else list(getattr(S, "members", ()))
    if not isinstance(S, (Box, UnionSet)) or not all(isinstance(b, Box) for b in boxes):
        raise TypeError("unsafe sets must be boxes or unions of boxes")
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    # closed cells; a relative slack of 1e-9 of the cell widths counts near-touching cells
    # too (grid edges and grown sets are rounded), which only disables more pairs
    tol = 1e-9 * np.maximum(hi - lo, 1e-300)
    out = np.zeros(abst.n_states, bool)
    for B in boxes:
        out |= np.all((lo <= B.hi + tol) & (hi >= B.lo - tol), axis=1)
    return out


def _boxes(S) -> list:
    """The boxes of a box or union of boxes (empty for None or an empty set)."""
    from ..core.geometry.sets import Box

    if S is None:
        return []
    if isinstance(S, Box):
        return [S]
    return [b for b in getattr(S, "members", ()) if isinstance(b, Box)]


def clear_between_instants(continuous_system, X, avoid, *, stay_in=None):
    """A rule ``keep(part, tau)`` for :func:`build_duration_abstraction` that keeps only the
    steps of length :math:`\\tau` whose start cell and successor cells keep the speed margin
    :math:`m = v\\tau/2` from ``avoid`` (and, with ``stay_in``, from the outside of that box):
    every time of such a step lies within :math:`\\tau/2` of one of its ends, and the state
    moves at most :math:`v_j` per unit time in coordinate :math:`j`, so the continuous-time
    state stays out of ``avoid`` (and in ``stay_in``) during the step (after Liu 2021,
    Prop. 3, and R-0065, with each step's own length: R-0074, new).

    - ``continuous_system``: the continuous-time record (its speed bound,
      :func:`ddma.core.guarantee.intersample.speed_bound`, must be known);
    - ``X``: a box of states that contains the grid's domain (where the steps start;
      checked);
    - ``avoid``: a box or union of boxes; ``stay_in``: a box (optional). On a grid with
      periodic axes they must be unbounded along those axes (the margin does not wrap;
      checked).
    - The speed bound need only hold for the inputs the parts use; pass a record whose
      input set is their box for a smaller margin.

    The rule raises ``ValueError`` when no finite speed bound is known. It keeps the margins
    it used (``keep.margins``, duration -> :class:`ddma.core.guarantee.intersample.SpeedMargin`),
    and :func:`build_duration_abstraction` calls ``keep.finish(result)``, which records in the
    result's guarantee that results hold between the chosen instants
    (:attr:`DurationGridAbstraction.between_samples`).
    """
    from ..core.geometry.sets import Box
    from ..core.guarantee.intersample import grow, speed_margin, walls

    margins = {}

    def keep(part, tau):
        dom = part.domain if part.domain is not None else Box(part.X.lo, part.X.hi)
        if np.any(np.asarray(X.lo) > dom.lo) or np.any(np.asarray(X.hi) < dom.hi):
            raise ValueError("X must contain the grid's domain (where the steps start)")
        for j in part.periodic:  # the margin does not wrap around a periodic coordinate
            for B in _boxes(avoid) + ([] if stay_in is None else [stay_in]):
                if np.isfinite(B.lo[j]) or np.isfinite(B.hi[j]):
                    raise ValueError(
                        f"axis {j} is periodic: the unsafe sets and stay_in must not "
                        "be bounded along it (the margin does not wrap)"
                    )
        sm = speed_margin(continuous_system, X, tau)
        if isinstance(sm, str):
            raise ValueError(f"no speed margin for tau = {tau:g}: {sm}")
        margins[float(tau)] = sm
        bad = np.zeros(part.n_states, bool)
        if avoid is not None:
            bad |= _cells_meeting(part, grow(avoid, sm.margin))
        if stay_in is not None:  # the slabs of X too close to a face of stay_in
            for w in walls(stay_in, X, sm.margin):
                bad |= _cells_meeting(part, w)
        return keep_clear(part, bad)

    def finish(abst):
        abst.between_samples = _between_guarantee(margins)
        return abst

    keep.margins = margins
    keep.finish = finish
    return keep


def _between_guarantee(margins) -> Guarantee:
    """The guarantee "results also hold between the chosen instants" (R-0074, new)."""
    from ..core.guarantee.intersample import SPEED_MARGIN_RESULT, SPEED_MARGIN_SOURCES

    parts = "; ".join(f"tau = {t:g}: {m.describe()}" for t, m in sorted(margins.items()))
    return Guarantee(
        SpecificationSatisfied("avoid_between_instants"),
        (
            Assumption(
                "speed_bound",
                "|dx_j/dt| <= v_j on the region of each duration (proven bound of the "
                "system's vector field)",
            ),
        ),
        sources=SPEED_MARGIN_SOURCES,
        results=(SPEED_MARGIN_RESULT, MOVE_MARGIN_RESULT),
        note=f"each step keeps the margin v tau / 2 of its own duration at both ends ({parts})",
    )
