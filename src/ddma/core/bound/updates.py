"""Data that keeps arriving (CR-11): which data a result rests on, and what an update
does to it.

A result built from data records its :class:`DataBasis`: the transitions it used (as
row fingerprints, so a later data set can be checked against them) and how results of
its kind respond to more data, a name in an open registry (:func:`data_responses`):

- ``"tightens"``: more transitions can only shrink the model, so a result proven with the
  old model still holds with the new one (it may only improve). The worst-case models
  from given bounds are of this kind: their bounds on a cell are a minimum (upper) and a
  maximum (lower) over the data points (``makdesi2024online``, eqs. (7)-(10); TAC 2024,
  Prop. 3: the map of the union of two data sets is the intersection of their maps), and a
  model that gives smaller successor boxes keeps every controlled invariant
  set of the larger one [elementary].
- ``"changes"``: the result must be recomputed when its data change. Bounds or confidence
  levels estimated from the data are of this kind: more data can enlarge an estimated
  bound (``makdesi2024datadriven``, Sec. IV: the disturbance bound is a maximum over the
  data), and a confidence statement is about one draw of the data.

:func:`after_update` reads a guarantee and a new data set and says, for the whole chain
of guarantees, whether the result is ``"unchanged"``, still ``"holds"``, or must be
recomputed (``"to_recompute"``), with the reasons. The rule (decided with Anas,
2026-12-16, "keep and grow where proven"): a result is kept only when every guarantee of
its chain that rests on data has response ``"tightens"``, its old data are all still in
the new data, and no assumption of the chain was estimated from data (``origin`` other
than ``"given"``). Everything else is marked to recompute; a recomputation that needs
independent draws must use data that are independent draws (closed-loop data are not;
:class:`~ddma.core.DataNeeds`).

:func:`update_safety` is the update step through model, abstraction and controller for
the grid abstractions: new transitions update the model (on a window around each point,
or everywhere), the abstraction is recomputed only in the cells whose model changed, and
the safety controller is recomputed keeping the old winning set when the result is kept.
The record design is new (no source); the facts it applies are cited above.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Optional

import numpy as np

from ..guarantee.guarantees import Citation, Guarantee
from .change import ChangeLimit, ValidDates
from .data import TransitionData

__all__ = [
    "DataResponse",
    "DataBasis",
    "UpdateVerdict",
    "UpdateResult",
    "data_responses",
    "register_data_response",
    "row_fingerprints",
    "fingerprint_rows",
    "data_basis",
    "with_data",
    "after_update",
    "update_safety",
    "update_controller",
    "update_reach_avoid",
    "VERDICT_STATES",
]

#: the states of :class:`UpdateVerdict`, from best to worst
VERDICT_STATES = ("unchanged", "holds", "to_recompute")


@dataclass(frozen=True)
class DataResponse:
    """How results of one kind respond to more data.

    - ``name``: the registry key.
    - ``keeps``: True when a result proven on some data still holds on any larger data set
      (the model only shrinks).
    - ``statement``: what the response means, in words.
    - ``sources``: where ``keeps`` is proven (needed when ``keeps`` is True).
    - ``with_estimated``: True when the sources also prove that old results survive while
      assumptions estimated from the data are re-estimated on the new data (for example
      bounds that grow with the data, together with a rule that grows the winning set
      under them). No registered response does yet: this is the room left for that
      research question (Anas, 2026-12-16). With False, a chain that rests on an
      estimated assumption is recomputed after new data.
    """

    name: str
    keeps: bool
    statement: str
    sources: tuple = ()
    with_estimated: bool = False

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "name": self.name,
            "keeps": self.keeps,
            "statement": self.statement,
            "sources": [s.to_dict() for s in self.sources],
            "with_estimated": self.with_estimated,
        }


_RESPONSES: dict[str, DataResponse] = {}


def register_data_response(response: DataResponse, *, replace_existing: bool = False):
    """Add a data response to the open registry. A response that keeps old results needs a
    source. Returns ``response``."""
    if not isinstance(response, DataResponse):
        raise TypeError("register a DataResponse")
    if not response.name:
        raise ValueError("a data response needs a non-empty name")
    if response.name in _RESPONSES and not replace_existing:
        raise ValueError(f"data response {response.name!r} is already registered")
    if response.keeps and not response.sources:
        raise ValueError("a response that keeps old results needs a source")
    if response.with_estimated and not response.keeps:
        raise ValueError("with_estimated needs a response that keeps old results")
    _RESPONSES[response.name] = response
    return response


def data_responses() -> Mapping[str, DataResponse]:
    """The registered data responses (read-only view)."""
    return MappingProxyType(_RESPONSES)


register_data_response(
    DataResponse(
        "tightens",
        True,
        "more transitions can only shrink the model (its bounds on a cell are a minimum and "
        "a maximum over the data points), so a result proven with the old model still holds "
        "and can only improve",
        (
            Citation("makdesi2024online", "Sec. 3.1, eqs. (7)-(10), Alg. 1"),
            Citation("makdesi2024datadriven", "Prop. 3"),
        ),
    )
)
register_data_response(
    DataResponse(
        "changes",
        False,
        "the result must be recomputed when its data change (for example bounds or "
        "confidence levels estimated from the data: more data can enlarge an estimated "
        "bound, and a confidence level is about one draw of the data)",
    )
)


def _rows(data: TransitionData) -> np.ndarray:
    """The columns that make a transition: state, input, successor when the data have
    states, else input, output and successor output (output-only data)."""
    if data.states is not None:
        parts = [data.states, data.inputs, data.successors]
    else:
        parts = [data.inputs, data.outputs, data.successor_outputs]
    return np.hstack([np.ascontiguousarray(p, dtype=float) for p in parts])


_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _splitmix(h: np.ndarray) -> np.ndarray:
    """The SplitMix64 finaliser (Steele, Lea and Flood 2014), elementwise on uint64."""
    h = h ^ (h >> np.uint64(30))
    h = h * _MIX1
    h = h ^ (h >> np.uint64(27))
    h = h * _MIX2
    return h ^ (h >> np.uint64(31))


def fingerprint_rows(rows) -> np.ndarray:
    """One 64-bit fingerprint per row of a 2-D array of numbers (see
    :func:`row_fingerprints`)."""
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64)) + 0.0  # -0.0 -> 0.0
    bits = np.ascontiguousarray(rows).view(np.uint64)
    with np.errstate(over="ignore"):
        h = np.full(bits.shape[0], np.uint64(bits.shape[1]) * _GOLDEN, dtype=np.uint64)
        for j in range(bits.shape[1]):
            h = _splitmix(h ^ (bits[:, j] + _GOLDEN))
    return h


def row_fingerprints(data: TransitionData, columns=None, dated: bool = False) -> np.ndarray:
    """One 64-bit fingerprint per transition: a hash of state, input and successor (of
    input, output and successor output for output-only data), computed column by column
    with the SplitMix64 mixer. Measured outputs of state data, and the run, step and batch
    indices, are not part of a transition. Equal transitions get equal fingerprints (0.0
    and -0.0 count as equal). Different transitions share a fingerprint with probability
    about :math:`2^{-64}` per pair: enough for bookkeeping, not a cryptographic check.

    ``columns``: hash only these columns of the transition row (state, input, successor
    concatenated), in this order; for a model of part of the transition, such as one
    successor coordinate as a function of some state and input coordinates
    (:class:`ddma.GrowthMap`). None: the whole row.

    ``dated``: the date is part of the transition (:attr:`TransitionData.times` is needed), for a
    system that changes: the same transition measured again later is new information."""
    if not isinstance(data, TransitionData):
        raise TypeError("row_fingerprints takes a TransitionData")
    rows = _rows(data)
    if columns is not None:
        columns = _columns(columns)
        if columns and max(columns) >= rows.shape[1]:
            raise ValueError(
                f"columns {columns} out of range for transitions of width {rows.shape[1]}"
            )
        rows = rows[:, list(columns)]
    if dated:
        if data.times is None:
            raise ValueError("these transitions have no dates (times)")
        rows = np.column_stack([rows, data.times])
    return fingerprint_rows(rows)


def _columns(columns) -> Optional[tuple]:
    """``columns`` as a tuple of non-negative ints (None stays None)."""
    if columns is None:
        return None
    out = tuple(int(c) for c in np.atleast_1d(np.asarray(columns, dtype=np.intp)))
    if not out or min(out) < 0:
        raise ValueError("columns must be a non-empty list of non-negative indices")
    return out


@dataclass(frozen=True, eq=False)
class DataBasis:
    """The data a result rests on, and how it responds to more data.

    - ``fingerprints``: the transitions used (:func:`row_fingerprints`), kept as a set:
      learning a transition twice teaches a model nothing new.
    - ``response``: a key of :func:`data_responses`.
    - ``batches``: the update batches of the data used (empty when not recorded).
    - ``scheme``: how the data were drawn (the sampling scheme's name).
    - ``note``: free text, e.g. which part of the data (the split of an estimator).
    - ``columns``: which columns of a transition row (state, input, successor
      concatenated) the fingerprints hash, for a result built from part of each
      transition (:func:`row_fingerprints`); None: the whole row.
    - ``dated``: whether the date is part of a transition (a system that changes).
    """

    fingerprints: Any
    response: str
    batches: tuple = ()
    scheme: str = "unknown"
    note: str = ""
    columns: Optional[tuple] = None
    dated: bool = False

    def __post_init__(self):
        fp = np.unique(np.asarray(self.fingerprints, dtype=np.uint64).ravel())
        fp.flags.writeable = False
        object.__setattr__(self, "fingerprints", fp)
        if self.response not in _RESPONSES:
            raise ValueError(
                f"unknown data response {self.response!r}; registered: {sorted(_RESPONSES)}"
            )
        object.__setattr__(self, "batches", tuple(int(b) for b in self.batches))
        object.__setattr__(self, "columns", _columns(self.columns))

    @property
    def n(self) -> int:
        """The number of distinct transitions."""
        return int(self.fingerprints.size)

    @property
    def response_record(self) -> DataResponse:
        """The registered :class:`DataResponse`."""
        return _RESPONSES[self.response]

    def fingerprints_of(self, data: TransitionData) -> np.ndarray:
        """The distinct fingerprints of ``data`` in this basis's columns (sorted)."""
        return np.unique(row_fingerprints(data, self.columns, self.dated))

    def covered_by(self, data: TransitionData) -> bool:
        """Whether every transition of this basis is in ``data``."""
        return bool(np.all(np.isin(self.fingerprints, self.fingerprints_of(data))))

    def same_as(self, data: TransitionData) -> bool:
        """Whether ``data`` holds exactly these transitions (repeats ignored)."""
        return np.array_equal(self.fingerprints_of(data), self.fingerprints)

    def union(self, other: "DataBasis") -> "DataBasis":
        """The basis of a result built from the data of both (same response and columns),
        for example the map of the union of two data sets."""
        if not isinstance(other, DataBasis):
            raise TypeError("union takes a DataBasis")
        if other.response != self.response or other.columns != self.columns:
            raise ValueError("bases must share response and columns")
        if other.dated != self.dated:
            raise ValueError("one basis counts the dates of its transitions, the other does not")
        return replace(
            self,
            fingerprints=np.union1d(self.fingerprints, other.fingerprints),
            batches=tuple(sorted(set(self.batches) | set(other.batches))),
            scheme=self.scheme if self.scheme == other.scheme else "mixed",
        )

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity): the count, not the fingerprints."""
        return {
            "n": self.n,
            "response": self.response,
            "batches": list(self.batches),
            "scheme": self.scheme,
            "note": self.note,
            "columns": None if self.columns is None else list(self.columns),
            **({"dated": True} if self.dated else {}),
        }

    def describe(self) -> str:
        """One line: how many transitions, and the response."""
        return f"on {self.n} transitions ({self.response})"


def data_basis(
    data: TransitionData, response: str, *, note: str = "", columns=None, dated: bool = False
) -> DataBasis:
    """The :class:`DataBasis` of a result built from ``data`` (or from the ``columns`` of
    its transitions, :func:`row_fingerprints`) with the given response. ``dated``: for a system
    that changes, the date is part of a transition."""
    if not isinstance(data, TransitionData):
        raise TypeError("data_basis takes a TransitionData")
    batches = () if data.batch is None else tuple(np.unique(data.batch).tolist())
    return DataBasis(
        row_fingerprints(data, columns, dated),
        response,
        batches=batches,
        scheme=data.sampling.scheme,
        note=note,
        columns=columns,
        dated=dated,
    )


def with_data(guarantee: Guarantee, basis: DataBasis) -> Guarantee:
    """``guarantee`` with its :attr:`~ddma.core.Guarantee.data` set to ``basis``."""
    if not isinstance(basis, DataBasis):
        raise TypeError("basis must be a DataBasis")
    return replace(guarantee, data=basis)


@dataclass(frozen=True)
class UpdateVerdict:
    """What new data do to a result.

    - ``state``: ``"unchanged"`` (the result rests on exactly the new data, or on no data),
      ``"holds"`` (more data, and the result is kept: it may improve when recomputed) or
      ``"to_recompute"``.
    - ``reasons``: one line per guarantee of the chain that decided the state.
    - ``added``: distinct transitions in the new data beyond those of the result (largest
      over the chain), None when no guarantee of the chain records its data.
    - ``valid_dates``: for a system that changes, the dates for which the old result holds
      (:class:`~ddma.core.ValidDates`): "holds" means until their end. None: no end.
    """

    state: str
    reasons: tuple = ()
    added: Optional[int] = None
    valid_dates: Optional[ValidDates] = None

    @property
    def keeps(self) -> bool:
        """True when the old result can be used as it is."""
        return self.state != "to_recompute"

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "state": self.state,
            "reasons": list(self.reasons),
            "added": self.added,
            **({} if self.valid_dates is None else {"valid_dates": self.valid_dates.to_dict()}),
        }

    def recompute(self, *reasons) -> "UpdateVerdict":
        """The same verdict turned into ``"to_recompute"``, with further reasons."""
        return replace(self, state="to_recompute", reasons=(*self.reasons, *reasons))


def _worst(a: str, b: str) -> str:
    return a if VERDICT_STATES.index(a) >= VERDICT_STATES.index(b) else b


def after_update(
    guarantee: Guarantee, data: TransitionData, *, change=None, now: Optional[float] = None
) -> UpdateVerdict:
    """Whether the result of ``guarantee`` survives the data set ``data`` (the old data
    and what arrived since). Rule decided with Anas, 2026-12-16 ("keep and grow where
    proven").

    For each guarantee of the chain that records a :class:`DataBasis`:

    - its transitions must all be in ``data``, else ``"to_recompute"`` (data removed or
      changed);
    - if ``data`` holds no other transitions, ``"unchanged"``;
    - otherwise ``"holds"`` when its response keeps old results, the chain's confidence is
      1 (no step holds only with a probability over the draw of the data) and no
      assumption of the chain was estimated (``origin`` other than ``"given"``; a response
      with ``with_estimated`` lifts this last condition), else ``"to_recompute"``.

    The verdict is the worst over the chain. A chain in which no guarantee records its
    data is ``"unchanged"`` when it is deterministic and rests on no estimated assumption
    (a model-based result), and ``"to_recompute"`` otherwise (it rests on data ddma cannot
    check).

    **A system that changes.** A result with dates (:meth:`~ddma.core.Guarantee.valid_dates`)
    holds until the end it already had: the verdict names it (``valid_dates``), new data never
    move it, and the verdict is ``"to_recompute"`` once ``now`` is later than that end (default:
    the date of the last transition in ``data``; without any date nobody can tell, which counts
    as over). ``change``: the limit on the change
    (:class:`~ddma.core.ChangeLimit` or a rate). With it, a result that names no dates is
    ``"to_recompute"`` too, because it was proven for a system that never changes; ddma can
    often give it an end date (:func:`ddma.methods.robustness_margins.end_date`), or a model for
    a period can be built. The same holds for a result whose dates rest on a smaller limit than
    ``change``, as far as the chain records its limits; that includes the limit behind the model,
    because old measurements may have been carried over with it. With the
    limit 0 the verdict is the one for a fixed system.

    Bounds that were estimated from data but
    recorded as given are read as given: record them as estimated
    (:func:`~ddma.core.estimated_bounds_assumptions`).
    """
    if not isinstance(guarantee, Guarantee):
        raise TypeError("after_update takes a Guarantee")
    if not isinstance(data, TransitionData):
        raise TypeError("data must be a TransitionData")
    verdict = _data_verdict(guarantee, data)
    dates = guarantee.valid_dates()
    if dates is None:
        if ChangeLimit.of(change) is None:
            return verdict
        return verdict.recompute(
            "the system changes, but the result was proven for a fixed one and names no end: "
            "give it an end date, or build a model for a period"
        )
    verdict = replace(verdict, valid_dates=dates)
    if now is None and data.times is not None and len(data):
        now = np.max(data.times)
    if now is None:
        return verdict.recompute(
            f"the result holds {dates.describe()}, and the data have no dates: pass now="
        )
    if not np.isfinite(now):
        raise ValueError("now must be a finite date")
    if dates.empty or now > dates.last:
        return verdict.recompute(f"the result holds {dates.describe()}; now it is {now:.12g}")
    for a in guarantee.all_assumptions():
        used = a.parameters.get("change")
        if isinstance(used, ChangeLimit) and not used.allows(change):
            return verdict.recompute(
                f"the result rests on a smaller limit on the change ({used.describe()}; "
                f"assumption {a.name!r}): build it again with the larger one"
            )
    return verdict


def _data_verdict(guarantee: Guarantee, data: TransitionData) -> UpdateVerdict:
    """:func:`after_update` for a system that never changes."""
    seen: dict = {}

    def fingerprints(columns, dated):
        if (columns, dated) not in seen:
            seen[columns, dated] = np.unique(row_fingerprints(data, columns, dated))
        return seen[columns, dated]

    estimated = [a.name for a in guarantee.all_assumptions() if a.origin != "given"]
    conf = guarantee.overall_confidence()
    random = conf is None or conf < 1.0
    state, reasons, added = "unchanged", [], None
    for g in guarantee.chain():
        b = g.data
        if b is None:
            continue
        rec = b.response_record
        try:
            fp = fingerprints(b.columns, b.dated)
        except ValueError:  # columns beyond the width of these data, or no dates
            fp = np.zeros(0, np.uint64)
        if not np.all(np.isin(b.fingerprints, fp)):
            s, why = "to_recompute", "some of its transitions are not in the new data"
        elif fp.size == b.n:
            s, why = "unchanged", "same transitions"
        elif not rec.keeps:
            s, why = "to_recompute", f"response {b.response!r}: recompute on new data"
        elif estimated and not rec.with_estimated:
            s = "to_recompute"
            why = (
                "more data only shrink the model, but the chain rests on assumptions "
                f"estimated from data ({', '.join(estimated)}): new data may refute them"
            )
        elif random:
            s = "to_recompute"
            why = (
                "the chain holds only with a confidence over one draw of the data; "
                "recompute on new independent draws"
            )
        else:
            s, why = "holds", "more data only shrink the model; the old result still holds"
        n_new = max(0, int(fp.size - b.n))
        added = n_new if added is None else max(added, n_new)
        reasons.append(f"{g.claim.kind} {b.describe()}: {why}")
        state = _worst(state, s)
    if added is None and (estimated or random):
        return UpdateVerdict(
            "to_recompute",
            (
                "no guarantee of the chain records its data, and the chain rests on estimated "
                "assumptions or a confidence level: recompute",
            ),  # fmt: skip
        )
    return UpdateVerdict(state, tuple(reasons), added)


# ---------------------------------------------------------------------- update step
@dataclass(frozen=True, eq=False)
class UpdateResult:
    """One update step through model, abstraction and controller (:func:`update_safety`).

    - ``controller``: the new safety controller.
    - ``verdict``: :func:`after_update` of the old controller's guarantee on the new data.
    - ``recomputed``: boolean mask of the state cells whose transitions were recomputed.
    - ``kept``: True when the old winning set was kept: not re-tested
      (:func:`update_safety`), or checked to lie in the new one
      (:func:`update_controller`). Always False when ``guarantee`` got its own end date: the
      verdict is then about the old controller only, and ``controller`` holds for the dates of
      its own guarantee.
    - ``grown``: number of winning cells added (negative if the set shrank, which only a
      recomputation from scratch can give).
    - ``data``: the whole data set after the step.
    """

    controller: Any
    verdict: UpdateVerdict
    recomputed: Any
    kept: bool
    grown: int
    data: TransitionData = field(repr=False, default=None)


def _learn(abstraction, new: TransitionData, window) -> np.ndarray:
    """Steps 1-2 of an update step: the model of ``abstraction`` learns ``new`` (on a
    window around each point, or everywhere) and the abstraction recomputes the
    transitions of the state cells whose model changed. Returns the mask of those cells."""
    model = abstraction.sim_map
    X, U, Xn = new.states, new.inputs, new.successors
    dated = {} if getattr(model, "change", None) is None else {"times": new.times}
    if not len(new):
        return np.zeros(abstraction.n_states, dtype=bool)
    if window is None:
        model.update(X, U, Xn, **dated)
        if hasattr(model, "changed_boxes"):
            model.changed_boxes = []
        return abstraction.refresh(np.ones(abstraction.n_states, dtype=bool))
    if not hasattr(model, "update_local"):
        raise TypeError(f"{type(model).__name__} has no windowed update")
    model.update_local(X, U, Xn, window=window, **dated)
    return abstraction.refresh()


def _check_new(data, new, model) -> None:
    """Refuse data the update step cannot learn, before anything changes."""
    if not isinstance(data, TransitionData) or not isinstance(new, TransitionData):
        raise TypeError("data and new must be TransitionData")
    if new.states is None and len(new):
        raise ValueError("the update step needs exact states")
    if len(new) and getattr(model, "change", None) is not None and new.times is None:
        raise ValueError("the model has a limit on the change: the new data need dates (times)")
    check = getattr(model, "_check_error", None)
    if len(new) and (check is not None or not new.sampling.exact_states):
        if check is None:
            raise ValueError(
                "the new states were read by a sensor with an error, and "
                f"{type(model).__name__} cannot account for it in an update step"
            )
        check(new)


def _enabled(abstraction):
    """A copy of the abstraction's table of enabled pairs, None when it has none (lazy)."""
    en = getattr(abstraction, "enabled", None)
    return None if en is None else np.array(en, dtype=bool, copy=True)


def _lost_inputs(before, abstraction) -> str:
    """Empty when every pair enabled ``before`` is still enabled, else why not. Data
    consistent with the model's assumptions only shrink successor boxes, which keeps every
    enabled pair enabled; new data that contradict them can empty a box or make it
    unbounded, which disables the pair."""
    after = _enabled(abstraction)
    if before is None or after is None or before.shape != after.shape:
        return ""
    lost = int(np.count_nonzero(before & ~after))
    return (
        f"{lost} cell-input pairs enabled before are disabled now (do the new data "
        "contradict the model's assumptions?)"
        if lost
        else ""
    )


def _guarantee_of(controller, abstraction, guarantee):
    """The guarantee whose chain the verdict reads: the given one, else the controller's,
    else (a controller without a guarantee of its own, such as a Büchi controller) the
    abstraction's."""
    if guarantee is not None:
        return guarantee
    g = getattr(controller, "guarantee", None)
    if g is None:
        g = getattr(abstraction, "guarantee", None)
    if not isinstance(g, Guarantee):
        raise TypeError("no guarantee to judge the update by: pass guarantee=")
    return g


def _verdict(guarantee: Guarantee, data: TransitionData, new: TransitionData, model):
    """Step 3's verdict: the whole data set and :func:`after_update` on it (a chain that
    records no data is recomputed once new data arrive), with the model's limit on the
    change."""
    change = getattr(model, "change", None)
    if len(new) and change is None and guarantee.valid_dates() is not None:
        raise ValueError(
            "the result has an end date because the system changes, but the model counts every "
            "measurement for ever: build a model with a limit on the change (change=, times=, "
            "valid_dates=) from all the data"
        )
    whole = data.extend(new) if len(new) else data
    if len(new) and all(g.data is None for g in guarantee.chain()):
        return whole, UpdateVerdict(
            "to_recompute",
            (
                "no guarantee of the chain records its data: ddma cannot tell whether more "
                "data only shrink the model",
            ),  # fmt: skip
        )
    return whole, after_update(guarantee, whole, change=change)


def _outlived(guarantee: Guarantee, verdict: UpdateVerdict, abstraction) -> str:
    """Empty, or why a result that still holds says nothing about a controller made on the updated
    ``abstraction``: it got its own end date, for the old controller only."""
    if not verdict.keeps or not any(g.own_dates for g in guarantee.chain()):
        return ""
    new = getattr(getattr(abstraction, "guarantee", None), "valid_dates", lambda: None)()
    return "this is about the old controller, which can be used until its end; the new one " + (
        "was made for a system that never changes, so nothing is proven about it here"
        if new is None
        else f"holds {new.describe()}"
    )


def update_safety(
    abstraction,
    controller,
    safe,
    data: TransitionData,
    new: TransitionData,
    *,
    window=None,
    guarantee: Optional[Guarantee] = None,
) -> UpdateResult:
    """One update step for a grid abstraction and its safety controller.

    ``abstraction`` is a :class:`ddma.SymbolicAbstraction` whose model
    (``abstraction.sim_map``) has ``update(X, U, Xnext)`` and, for ``window``,
    ``update_local(X, U, Xnext, window)``; ``controller`` is the current safety controller
    for the safe cells ``safe``; ``data`` the transitions the model has seen and ``new`` the
    ones that arrived since.

    1. The model learns ``new``: on the cells within ``window`` cells of each point
       (``makdesi2024online``, eqs. (9)-(10); thesis Sec. 3.2), or everywhere when
       ``window`` is None.
    2. The abstraction recomputes the transitions of the state cells whose model changed
       (all of them after an update everywhere).
    3. The verdict of :func:`after_update` on ``guarantee`` (default: the old controller's
       guarantee) decides the controller step: kept, the old winning set is passed as
       known winning (it stays controlled invariant and the new maximal set contains it;
       :func:`ddma.safety` checks this once and the step falls back to a recomputation if
       the check fails); otherwise the safety controller is recomputed from scratch.

    A chain in which no guarantee records its data is recomputed: only a model that
    records its data (:attr:`ddma.BoundedDerivativeModel.data_basis`) says that more data
    only shrink it. Returns an :class:`UpdateResult`. For reach-avoid and the other
    solvers see :func:`update_reach_avoid` and :func:`update_controller`.
    """
    from ...synthesis.controllers import safety

    _check_new(data, new, abstraction.sim_map)
    guarantee = _guarantee_of(controller, abstraction, guarantee)
    whole, verdict = _verdict(guarantee, data, new, abstraction.sim_map)
    before = _enabled(abstraction)
    recomputed = _learn(abstraction, new, window)
    why = _lost_inputs(before, abstraction) if verdict.keeps else ""
    if why:
        verdict = verdict.recompute(why)
    old = np.asarray(controller.domain, dtype=bool)
    ctrl, kept = None, False
    if verdict.keeps and old.any():
        try:
            ctrl, kept = safety(abstraction, safe, known_winning=old), True
        except ValueError as err:  # old set not invariant for the new model: recompute
            verdict = verdict.recompute(f"old winning set refused: {err}")
    if ctrl is None:
        ctrl = safety(abstraction, safe)
    why = _outlived(guarantee, verdict, abstraction)
    if why:
        kept, verdict = False, replace(verdict, reasons=(*verdict.reasons, why))
    grown = int(ctrl.domain.sum()) - int(old.sum())
    return UpdateResult(ctrl, verdict, recomputed, kept, grown, whole)


def update_controller(
    abstraction,
    controller,
    data: TransitionData,
    new: TransitionData,
    synthesize,
    *,
    window=None,
    guarantee: Optional[Guarantee] = None,
    compare=None,
) -> UpdateResult:
    """One update step for a grid abstraction and a controller of any solver.

    Steps 1 and 2 as in :func:`update_safety` (the model learns ``new``, the abstraction
    recomputes the cells whose model changed). Step 3: ``synthesize(abstraction)`` (for
    example ``lambda a: ddma.generalized_buchi(a, targets, avoid)``) recomputes the
    controller on the updated abstraction, and the verdict of :func:`after_update` on
    ``guarantee`` (default: the old controller's guarantee) says whether the old result
    still holds.

    When it holds, the old winning set must lie in the new one: for data consistent with
    the model's assumptions, a model that only shrinks gives successor boxes inside the old
    ones, so each pair of the updated abstraction has a subset of its old successor cells
    and every pair enabled before stays enabled (enabling is monotone in the box: a pair
    is disabled when its box is empty, unbounded or leaves the domain); every run of the
    updated
    abstraction under a controller is then a run of the old one, and a controller that won
    a specification on the runs of the old abstraction (safety, reach-avoid, Büchi, any
    property of runs) still wins it [elementary]. The step checks that every pair enabled
    before is still enabled (new data that contradict the assumptions can disable one) and
    ``compare(old, new)`` (default: the domains), and reports a failure as
    ``"to_recompute"`` with the reason; ``kept`` is True when the checks passed. The new
    controller is the recomputed one either way. ``guarantee``: default the controller's,
    or the abstraction's for a controller without one (such as a Büchi controller). New
    transitions must have exact states; the verdict is taken before the
    model learns them. Returns an :class:`UpdateResult`.
    """
    _check_new(data, new, abstraction.sim_map)
    if not callable(synthesize):
        raise TypeError("synthesize must be a callable abstraction -> controller")
    guarantee = _guarantee_of(controller, abstraction, guarantee)
    whole, verdict = _verdict(guarantee, data, new, abstraction.sim_map)
    before = _enabled(abstraction)
    recomputed = _learn(abstraction, new, window)
    why = _lost_inputs(before, abstraction) if verdict.keeps else ""
    if why:
        verdict = verdict.recompute(why)
    ctrl = synthesize(abstraction)
    old = np.asarray(controller.domain, dtype=bool).ravel()
    dom = np.asarray(ctrl.domain, dtype=bool).ravel()
    kept = False
    if verdict.keeps:
        why = (compare or _domain_grows)(controller, ctrl)
        if why:
            verdict = verdict.recompute(f"old result not kept: {why}")
        else:
            kept = True
    why = _outlived(guarantee, verdict, abstraction)
    if why:
        kept, verdict = False, replace(verdict, reasons=(*verdict.reasons, why))
    return UpdateResult(ctrl, verdict, recomputed, kept, int(dom.sum()) - int(old.sum()), whole)


def _domain_grows(old, new) -> str:
    """Empty when the domain of ``new`` contains that of ``old``, else why not."""
    a = np.asarray(old.domain, dtype=bool).ravel()
    b = np.asarray(new.domain, dtype=bool).ravel()
    lost = int(np.count_nonzero(a & ~b))
    return f"{lost} cells of the old winning set are not winning any more" if lost else ""


def _steps_shrink(old, new) -> str:
    """Empty when the domain of ``new`` contains that of ``old`` and no cell of the old
    domain needs more steps than before, else why not."""
    why = _domain_grows(old, new)
    if why or old.value is None or new.value is None:
        return why
    a = np.asarray(old.domain, dtype=bool).ravel()
    vo = np.asarray(old.value, float).ravel()[a]
    vn = np.asarray(new.value, float).ravel()[a]
    worse = int(np.count_nonzero(vn > vo))
    return f"{worse} cells need more steps than before" if worse else ""


def update_reach_avoid(
    abstraction,
    controller,
    target,
    avoid,
    data: TransitionData,
    new: TransitionData,
    *,
    window=None,
    guarantee: Optional[Guarantee] = None,
    progress=(),
) -> UpdateResult:
    """One update step for a grid abstraction and its reach-avoid controller
    (:func:`ddma.reach_avoid` with ``target``, ``avoid`` and ``progress``):
    :func:`update_controller` with the reach-avoid solver.

    The reach-avoid controller is recomputed on the updated abstraction (its values, the
    numbers of steps, can change everywhere). When the verdict says the old result holds,
    the old winning set lies in the new one and, without progress facts, no cell of it
    needs more steps than before: the old controller still reaches the target within its
    old number of steps on the updated abstraction, and the new value is the least such
    number (Algorithm 1 of Reissig and Rungger 2019 with cost 1 per step, R-0068)
    [elementary]. Both are checked; a failure is reported as ``"to_recompute"``.
    """
    from ...synthesis.controllers import reach_avoid

    progress = tuple(progress)

    def synthesize(a):
        return reach_avoid(a, target, avoid, progress=progress)

    return update_controller(
        abstraction, controller, data, new, synthesize, window=window, guarantee=guarantee,
        compare=_domain_grows if progress else _steps_shrink,
    )  # fmt: skip
