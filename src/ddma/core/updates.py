"""Data that keeps arriving (CR-11): which data a result rests on, and what an update
does to it.

A result built from data records its :class:`DataBasis`: the transitions it used (as
row fingerprints, so a later data set can be checked against them) and how results of
its kind respond to more data, a name in an open registry (:func:`data_responses`):

- ``"tightens"``: more transitions can only shrink the model, so a result proven with the
  old model still holds with the new one (it may only improve). The worst-case models
  from given bounds are of this kind: their bounds on a cell are a minimum (upper) and a
  maximum (lower) over the data points (``makdesi2024online``, eqs. (7)-(10); TAC 2024,
  Thm. 1), and a model that gives smaller successor boxes keeps every controlled invariant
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

from .data import TransitionData
from .guarantees import Citation, Guarantee

__all__ = [
    "DataResponse",
    "DataBasis",
    "UpdateVerdict",
    "UpdateResult",
    "data_responses",
    "register_data_response",
    "row_fingerprints",
    "data_basis",
    "with_data",
    "after_update",
    "update_safety",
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
    """

    name: str
    keeps: bool
    statement: str
    sources: tuple = ()

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "name": self.name,
            "keeps": self.keeps,
            "statement": self.statement,
            "sources": [s.to_dict() for s in self.sources],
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
            Citation("makdesi2024datadriven", "Thm. 1"),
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


def _rows(data: TransitionData):
    parts = [data.states, data.inputs, data.successors, data.outputs, data.successor_outputs]
    parts = [np.ascontiguousarray(p, dtype=float) for p in parts if p is not None]
    return np.hstack(parts) if parts else np.zeros((len(data), 0))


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


def row_fingerprints(data: TransitionData) -> np.ndarray:
    """One 64-bit fingerprint per transition: a hash of the row's values (state, input,
    successor and the outputs when present), computed column by column with the SplitMix64
    mixer. Equal transitions get equal fingerprints (0.0 and -0.0 count as equal); the
    run, step and batch indices are not part of a row. Different rows share a fingerprint
    with probability about :math:`2^{-64}` per pair: enough for bookkeeping, not a
    cryptographic check."""
    if not isinstance(data, TransitionData):
        raise TypeError("row_fingerprints takes a TransitionData")
    rows = _rows(data) + 0.0  # -0.0 -> 0.0
    bits = np.ascontiguousarray(rows, dtype=np.float64).view(np.uint64)
    with np.errstate(over="ignore"):
        h = np.full(bits.shape[0], np.uint64(bits.shape[1]) * _GOLDEN, dtype=np.uint64)
        for j in range(bits.shape[1]):
            h = _splitmix(h ^ (bits[:, j] + _GOLDEN))
    return h


def _contains(big: np.ndarray, small: np.ndarray) -> bool:
    """Whether the multiset ``small`` is contained in the multiset ``big``."""
    if small.size > big.size:
        return False
    vs, cs = np.unique(small, return_counts=True)
    vb, cb = np.unique(big, return_counts=True)
    pos = np.searchsorted(vb, vs)
    ok = pos < vb.size
    if not np.all(ok):
        return False
    return bool(np.all(vb[pos] == vs) and np.all(cb[pos] >= cs))


@dataclass(frozen=True, eq=False)
class DataBasis:
    """The data a result rests on, and how it responds to more data.

    - ``fingerprints``: one per transition used (:func:`row_fingerprints`), a multiset.
    - ``response``: a key of :func:`data_responses`.
    - ``batches``: the update batches of the data used (empty when not recorded).
    - ``scheme``: how the data were drawn (the sampling scheme's name).
    - ``note``: free text, e.g. which part of the data (the split of an estimator).
    """

    fingerprints: Any
    response: str
    batches: tuple = ()
    scheme: str = "unknown"
    note: str = ""

    def __post_init__(self):
        fp = np.asarray(self.fingerprints, dtype=np.uint64).ravel().copy()
        fp.flags.writeable = False
        object.__setattr__(self, "fingerprints", fp)
        if self.response not in _RESPONSES:
            raise ValueError(
                f"unknown data response {self.response!r}; registered: {sorted(_RESPONSES)}"
            )
        object.__setattr__(self, "batches", tuple(int(b) for b in self.batches))

    @property
    def n(self) -> int:
        """The number of transitions."""
        return int(self.fingerprints.size)

    @property
    def response_record(self) -> DataResponse:
        """The registered :class:`DataResponse`."""
        return _RESPONSES[self.response]

    def covered_by(self, data: TransitionData) -> bool:
        """Whether every transition of this basis is in ``data`` (as a multiset)."""
        return _contains(row_fingerprints(data), self.fingerprints)

    def same_as(self, data: TransitionData) -> bool:
        """Whether ``data`` holds exactly these transitions (as a multiset)."""
        fp = row_fingerprints(data)
        return fp.size == self.n and _contains(fp, self.fingerprints)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity): the count, not the fingerprints."""
        return {
            "n": self.n,
            "response": self.response,
            "batches": list(self.batches),
            "scheme": self.scheme,
            "note": self.note,
        }

    def describe(self) -> str:
        """One line: how many transitions, and the response."""
        return f"on {self.n} transitions ({self.response})"


def data_basis(data: TransitionData, response: str, *, note: str = "") -> DataBasis:
    """The :class:`DataBasis` of a result built from ``data`` with the given response."""
    if not isinstance(data, TransitionData):
        raise TypeError("data_basis takes a TransitionData")
    batches = () if data.batch is None else tuple(np.unique(data.batch).tolist())
    return DataBasis(
        row_fingerprints(data), response, batches=batches, scheme=data.sampling.scheme, note=note
    )


def with_data(guarantee: Guarantee, basis: DataBasis) -> Guarantee:
    """``guarantee`` with its :attr:`~ddma.core.Guarantee.data` set to ``basis``."""
    if not isinstance(basis, DataBasis):
        raise TypeError("basis must be a DataBasis")
    return replace(guarantee, data=basis)


@dataclass(frozen=True)
class UpdateVerdict:
    """What new data do to a result.

    - ``state``: ``"unchanged"`` (the data the result rests on are exactly the new data),
      ``"holds"`` (more data, and the result is kept: it may improve when recomputed) or
      ``"to_recompute"``.
    - ``reasons``: one line per guarantee of the chain that decided the state.
    - ``added``: transitions in the new data beyond those of the result (largest over the
      chain), None when no guarantee of the chain rests on data.
    """

    state: str
    reasons: tuple = ()
    added: Optional[int] = None

    @property
    def keeps(self) -> bool:
        """True when the old result can be used as it is."""
        return self.state != "to_recompute"

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"state": self.state, "reasons": list(self.reasons), "added": self.added}


def _worst(a: str, b: str) -> str:
    return a if VERDICT_STATES.index(a) >= VERDICT_STATES.index(b) else b


def after_update(guarantee: Guarantee, data: TransitionData) -> UpdateVerdict:
    """Whether the result of ``guarantee`` survives the data set ``data`` (the old data
    and what arrived since).

    For each guarantee of the chain that records a :class:`DataBasis`:

    - its data must all be in ``data``, else ``"to_recompute"`` (data removed or changed);
    - if ``data`` holds no other transitions, ``"unchanged"``;
    - otherwise ``"holds"`` when its response keeps old results and no assumption of the
      chain was estimated (``origin`` other than ``"given"``), else ``"to_recompute"``.

    The verdict is the worst over the chain. A chain without any data basis is
    ``"unchanged"`` (it does not rest on recorded data).
    """
    if not isinstance(guarantee, Guarantee):
        raise TypeError("after_update takes a Guarantee")
    if not isinstance(data, TransitionData):
        raise TypeError("data must be a TransitionData")
    fp = row_fingerprints(data)
    estimated = [a.name for a in guarantee.all_assumptions() if a.origin != "given"]
    state, reasons, added = "unchanged", [], None
    for g in guarantee.chain():
        b = g.data
        if b is None:
            continue
        if not _contains(fp, b.fingerprints):
            s, why = "to_recompute", "some of its transitions are not in the new data"
        elif fp.size == b.n:
            s, why = "unchanged", "same transitions"
        elif not b.response_record.keeps:
            s, why = "to_recompute", f"response {b.response!r}: recompute on new data"
        elif estimated:
            s = "to_recompute"
            why = (
                "more data only shrink the model, but the chain rests on assumptions "
                f"estimated from data ({', '.join(estimated)}): new data may refute them"
            )
        else:
            s, why = "holds", "more data only shrink the model; the old result still holds"
        n_new = int(fp.size - b.n)
        added = n_new if added is None else max(added, n_new)
        reasons.append(f"{g.claim.kind} {b.describe()}: {why}")
        state = _worst(state, s)
    return UpdateVerdict(state, tuple(reasons), added)


# ---------------------------------------------------------------------- update step
@dataclass(frozen=True, eq=False)
class UpdateResult:
    """One update step through model, abstraction and controller (:func:`update_safety`).

    - ``controller``: the new safety controller.
    - ``verdict``: :func:`after_update` of the old controller's guarantee on the new data.
    - ``recomputed``: boolean mask of the state cells whose transitions were recomputed.
    - ``kept``: True when the old winning set was kept (not re-tested).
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
       guarantee with the model's data basis, see below) decides the controller step:
       kept, the old winning set is passed as known winning (it stays controlled invariant
       and the new maximal set contains it); otherwise the safety controller is recomputed
       from scratch.

    The default guarantee is the old controller's. Its chain holds the model's
    :class:`DataBasis` when the model records one (:attr:`ddma.BoundedDerivativeModel.data_basis`);
    otherwise ``data`` is attached with response ``"tightens"``. Either way a chain that rests
    on assumptions estimated from data is recomputed (:func:`after_update`). Returns an
    :class:`UpdateResult`.
    """
    from ..synthesis.controllers import safety

    if not isinstance(data, TransitionData) or not isinstance(new, TransitionData):
        raise TypeError("data and new must be TransitionData")
    model = abstraction.sim_map
    if guarantee is None:
        guarantee = controller.guarantee
        if all(g.data is None for g in guarantee.chain()):
            guarantee = with_data(guarantee, data_basis(data, "tightens"))
    X, U, Xn = new.states, new.inputs, new.successors
    if X is None:
        raise ValueError("the update step needs exact states")
    if len(new):
        if window is None:
            model.update(X, U, Xn)
            if hasattr(model, "changed_boxes"):
                model.changed_boxes = []
            recomputed = abstraction.refresh(np.ones(abstraction.n_states, dtype=bool))
        else:
            if not hasattr(model, "update_local"):
                raise TypeError(f"{type(model).__name__} has no windowed update")
            model.update_local(X, U, Xn, window=window)
            recomputed = abstraction.refresh()
    else:
        recomputed = np.zeros(abstraction.n_states, dtype=bool)
    whole = data.extend(new) if len(new) else data
    verdict = after_update(guarantee, whole)
    old = np.asarray(controller.domain, dtype=bool)
    if verdict.keeps and old.any():
        ctrl = safety(abstraction, safe, known_winning=old)
        kept = True
    else:
        ctrl = safety(abstraction, safe)
        kept = False
    grown = int(ctrl.domain.sum()) - int(old.sum())
    return UpdateResult(ctrl, verdict, recomputed, kept, grown, whole)
