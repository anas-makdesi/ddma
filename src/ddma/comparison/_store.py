"""Persistent store of comparison runs: a run that has been computed once is loaded, not
recomputed, and its raw result is kept so that new criteria and figures need no rerun.

Design (new, not from a published source; ddma engineering):

* A run is identified by a **key**, the digest of what determines its result: the method
  (name, ``version``, fixed ``parameters``), the benchmark entry (ID and a fingerprint of
  its sets, specification and setup), the budget (sizes, seed and the options that change
  results; execution options such as ``workers`` are left out, :data:`EXECUTION_OPTIONS`),
  and a digest of the shared data draw. The code version (git commit, ddma version) is
  recorded with every run but is not part of the key: a method whose behaviour changes
  must raise its ``version`` (:func:`~ddma.comparison.register`), so unrelated edits do not
  throw away slow runs. ``refresh=True`` recomputes anyway.
* What is kept per run depends on the store's **level** (:data:`LEVELS`):

  - ``"scores"``: the run record (metrics, guarantee, budget, messages, provenance);
  - ``"set"`` (default): also the per-test-point values of the task's evaluation
    (``pointwise.npz``) and the computed set with its controller, so figures and
    set-based criteria need no rerun. A :class:`Codec` that knows the result's kind
    writes its set form (``portable-<codec>.npz``, plain arrays that do not depend on
    ddma's classes); a result no codec knows is kept whole (compressed pickle, whatever
    its form: polytopes, interval-MDP bounds, a model with an error bound, ...) when it
    is small (``max_fallback_bytes``);
  - ``"full"``: also the whole result object, abstraction included, and the codecs'
    full forms.

  Codecs are an open registry (:func:`register_codec`); the built-in ones store the
  winning cells of grid controllers and their lower closures. What to keep for which
  test is open to change (Anas, 2026-12-07: agree on it when the comparison phase
  starts); the level and the codecs are the places to change it.
* Layout: ``<root>/<benchmark>/<method>/<key>/`` with ``run.json`` (human readable),
  ``run.pkl`` and, as kept, ``pointwise.npz``, ``portable-*.npz``, ``result.pkl.gz``.
  Entries are written to a temporary folder and renamed, so parallel runs do not leave
  half-written entries. Large stores stay out of the git history: keep them on the
  machine that ran them and archive them with :meth:`ResultStore.pack` (a ``.tar`` file,
  for example a GitHub release asset or the project's file store).

Unpickling runs code: load only stores you or the project wrote.
"""

from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import json
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._moved import new_location, old_paths

#: Format of a store entry; raised when the layout changes incompatibly.
STORE_FORMAT = 1

#: What a store keeps of each run, from least to most (:class:`ResultStore`).
LEVELS = ("scores", "set", "full")

#: Budget options that change how a run is executed but not its result; they are left out
#: of the key (open: :func:`register_execution_option`). ``blas_threads`` can change the
#: last digits of linear-algebra sums, as another machine would.
EXECUTION_OPTIONS: set[str] = {"workers", "timing_repeats", "blas_threads"}


def register_execution_option(name: str) -> None:
    """Declare a budget option that does not change results (left out of the run key)."""
    EXECUTION_OPTIONS.add(str(name))


# ----------------------------------------------------------------------------- codecs


@dataclass(frozen=True)
class Codec:
    """A compact, class-independent form of one kind of result.

    - ``name``: short name, used in the file name ``portable-<name>.npz``.
    - ``matches(result) -> bool``: whether the codec knows the result.
    - ``encode(result, level) -> (arrays, meta)``: named numpy arrays and JSON-ready
      metadata; ``level`` is the store's level (:data:`LEVELS`): ``"set"`` asks for the
      computed set and controller only, ``"full"`` may add the abstraction itself.
    - ``decode(arrays, meta) -> object`` (optional): an object with the capabilities the
      tasks and figures use (``contains``, ...), rebuilt without the original classes.
    - ``description``: what the arrays mean (written next to them).
    """

    name: str
    matches: Callable[[Any], bool]
    encode: Callable[[Any], tuple[Mapping[str, np.ndarray], Mapping[str, Any]]]
    decode: Callable[[Mapping[str, np.ndarray], Mapping[str, Any]], Any] | None = None
    description: str = ""


_CODECS: dict[str, Codec] = {}


def register_codec(codec: Codec, *, replace_existing: bool = False) -> Codec:
    """Add a codec for a kind of result (see :class:`Codec`)."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", codec.name):
        raise ValueError(f"codec name {codec.name!r}: use letters, digits, '_', '.', '-'")
    if codec.name in _CODECS and not replace_existing:
        raise ValueError(f"codec {codec.name!r} is already registered")
    _CODECS[codec.name] = codec
    return codec


def codecs() -> dict[str, Codec]:
    """The registered codecs, those that the built-in methods bring included."""
    from ..catalogue._registry import _load_builtin

    _load_builtin()
    return dict(_CODECS)


def _smallest_uint(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.size == 0 or a.min() < 0:
        return a
    top = int(a.max())
    for dt in (np.uint8, np.uint16, np.uint32):
        if top <= np.iinfo(dt).max:
            return a.astype(dt)
    return a


def _cellset_parts(result):
    """(controller, abstraction) of a result that is the winning cells of a grid
    controller (``result.controller`` with ``domain`` over ``abstraction.X``), else
    None."""
    c = getattr(result, "controller", None)
    a = getattr(c, "abstraction", None)
    X = getattr(a, "X", None)
    U = getattr(a, "U", None)
    if (
        c is None
        or not hasattr(c, "domain")
        or not all(hasattr(X, k) for k in ("lo", "hi", "shape"))
        or not hasattr(U, "cell_boxes")
        or not hasattr(U, "n_cells")
    ):
        return None
    return c, a


def _allowed(c, a) -> np.ndarray:
    """allowed[q, p] of a controller (computed for the domain cells of a lazy one)."""
    allowed = getattr(c, "allowed", None)
    if isinstance(allowed, np.ndarray):
        return np.asarray(allowed, bool)
    domain = np.asarray(c.domain, bool).reshape(-1)
    out = np.zeros((domain.size, int(a.U.n_cells)), bool)
    for q in np.flatnonzero(domain):
        out[q] = c.allowed_row(int(q))
    return out


def _encode_cellset(result, level):
    c, a = _cellset_parts(result)
    X = a.X
    domain = np.asarray(c.domain, bool).reshape(-1)
    allowed = _allowed(c, a)
    ulo, uhi = a.U.cell_boxes(np.arange(int(a.U.n_cells)))
    arrays = {
        "X_lo": np.asarray(X.lo, float),
        "X_hi": np.asarray(X.hi, float),
        "shape": np.asarray(X.shape, np.int64),
        "domain": domain,
        # rows of the domain cells only: the controller outside the domain is empty
        "allowed_domain": allowed[domain],
        "input_lo": np.asarray(ulo, float),
        "input_hi": np.asarray(uhi, float),
    }
    edges = getattr(X, "edges", None)
    if edges is not None:
        for i, e in enumerate(edges):
            arrays[f"edges_{i}"] = np.asarray(e, float)
    elif hasattr(X, "cell_boxes") and len(X.shape) == 1:  # cells that form no grid
        arrays["cell_lo"], arrays["cell_hi"] = X.cell_boxes(np.arange(X.n_cells))
    value = getattr(c, "value", None)
    if isinstance(value, np.ndarray):
        arrays["value_domain"] = np.asarray(value).reshape(-1)[domain]
        # the value is a proven step count only for some controllers (no progress facts):
        # mark it, so that a stored set gives a time bound only where the live one did
        if getattr(c, "proves_steps", False):
            arrays["value_is_steps"] = np.asarray(True)
    if not getattr(result, "certifies_points", True):  # right for most states only (R-0097)
        arrays["certifies_points"] = np.asarray(False)
    if level == "full" and all(
        isinstance(getattr(a, k, None), np.ndarray) for k in ("enabled", "first", "last")
    ):
        arrays["enabled"] = np.asarray(a.enabled, bool)
        arrays["first"] = _smallest_uint(a.first)
        arrays["last"] = _smallest_uint(a.last)
    elif level == "full" and "cell_lo" in arrays and isinstance(a.succ_ptr, np.ndarray):
        arrays["enabled"] = np.asarray(a.enabled, bool)
        arrays["succ_ptr"] = np.asarray(a.succ_ptr, np.int64)
        arrays["succ_idx"] = _smallest_uint(a.succ_idx)
    meta = {"type": type(result).__name__, "abstraction": type(a).__name__}
    return arrays, meta


class GridWinningSet:
    """The winning (or safe) cells of a grid controller and its inputs, rebuilt from the
    stored arrays of the ``grid_cells`` codec, without ddma's abstraction classes.

    ``contains(x)``: whether each row of ``x`` lies in a winning cell (cells half-open,
    the last one closed, as :class:`ddma.UniformPartition`). ``safe_input(x)``: the
    centre of the first allowed input cell of the cell of ``x`` (the rule of
    :class:`ddma.Controller` with ``pick="center"``), ``None`` outside the set.
    ``domain_grid()``: the winning cells over the grid shape.
    """

    def __init__(self, arrays, meta=None):
        self.arrays = dict(arrays)
        self.meta = dict(meta or {})
        self.shape = tuple(int(s) for s in self.arrays["shape"])
        n = len(self.shape)
        self._boxes = None
        if "cell_lo" in self.arrays:  # cells of any size and place: no edges
            from ..core.finite_model.multiresolution import BoxPartition

            self._boxes = BoxPartition(self.arrays["cell_lo"], self.arrays["cell_hi"])
            self.edges = None
        elif all(f"edges_{i}" in self.arrays for i in range(n)):
            self.edges = [np.asarray(self.arrays[f"edges_{i}"], float) for i in range(n)]
        else:
            lo, hi = self.arrays["X_lo"], self.arrays["X_hi"]
            self.edges = [np.linspace(lo[i], hi[i], self.shape[i] + 1) for i in range(n)]
        self.domain = np.asarray(self.arrays["domain"], bool).reshape(-1)
        #: False when no given state is certified (:class:`ddma.core.MostStates`)
        self.certifies_points = bool(self.arrays.get("certifies_points", True))
        self._row = np.full(self.domain.size, -1, np.int64)
        self._row[self.domain] = np.arange(int(self.domain.sum()))

    def _cells(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        if self._boxes is not None:
            q = np.full(len(x), -1, np.int64)
            ok = self._boxes.contains(x)
            q[ok] = self._boxes.index_of(x[ok])
            return q
        idx = []
        ok = np.ones(len(x), bool)
        for i, e in enumerate(self.edges):
            j = np.searchsorted(e, x[:, i], side="right") - 1
            j = np.where(x[:, i] == e[-1], len(e) - 2, j)
            ok &= (j >= 0) & (j < len(e) - 1)
            idx.append(np.clip(j, 0, len(e) - 2))
        q = np.full(len(x), -1, np.int64)
        if ok.any():
            q[ok] = np.ravel_multi_index(tuple(i[ok] for i in idx), self.shape)
        return q

    def contains(self, x):
        """Whether each row of ``x`` lies in a winning cell."""
        q = self._cells(x)
        out = np.zeros(len(q), bool)
        out[q >= 0] = self.domain[q[q >= 0]]
        return out

    def safe_input(self, x):
        """Centre of the first allowed input cell at ``x`` (``None`` outside the set)."""
        q = int(self._cells(np.asarray(x, float).reshape(1, -1))[0])
        if q < 0 or not self.domain[q]:
            return None
        ps = np.flatnonzero(self.arrays["allowed_domain"][self._row[q]])
        if ps.size == 0:
            return None
        p = ps[0]
        return 0.5 * (self.arrays["input_lo"][p] + self.arrays["input_hi"][p])

    def safe_inputs(self, x):
        """``(u, has)``: :meth:`safe_input` at all rows of ``x`` at once (the comparison's
        batched check); ``u`` is NaN where ``has`` is False."""
        q = self._cells(x)
        has = q >= 0
        has[has] = self.domain[q[has]]
        p = np.full(len(q), -1, np.intp)
        if has.any():
            rows = np.asarray(self.arrays["allowed_domain"], bool)[self._row[q[has]]]
            p[has] = np.where(rows.any(axis=1), rows.argmax(axis=1), -1)
        has = p >= 0
        lo = np.asarray(self.arrays["input_lo"], float)
        hi = np.asarray(self.arrays["input_hi"], float)
        u = 0.5 * (lo[np.maximum(p, 0)] + hi[np.maximum(p, 0)])
        u[~has] = np.nan
        return u, has

    def steps_bound(self, x) -> np.ndarray:
        """Proven worst-case number of steps to the target from each row of ``x``: the
        stored value of its cell when the controller marked it as a step count
        (``value_is_steps``; :meth:`ddma.Controller.steps_bound`), else ``inf``."""
        q = self._cells(x)
        out = np.full(len(q), np.inf)
        if "value_domain" not in self.arrays or not bool(self.arrays.get("value_is_steps")):
            return out
        has = q >= 0
        has[has] = self.domain[q[has]]
        out[has] = np.asarray(self.arrays["value_domain"], float)[self._row[q[has]]]
        return out

    def domain_grid(self) -> np.ndarray:
        """The winning cells as a boolean array over the grid shape."""
        return self.domain.reshape(self.shape)


register_codec(
    Codec(
        "grid_cells",
        matches=lambda r: _cellset_parts(r) is not None,
        encode=_encode_cellset,
        decode=lambda arrays, meta: GridWinningSet(arrays, meta),
        description=(
            "winning cells of a grid controller: X_lo, X_hi, shape (cells per axis; C order "
            "of the flat cell index), edges_i (cell edges per axis), domain (winning "
            "cells), allowed_domain (allowed input cells, rows of the winning cells in "
            "order), input_lo/input_hi (input cells), value_domain (steps to the target, "
            "reach-avoid only; value_is_steps marks a proven step count), certifies_points "
            "(only when false: no given state is certified). Level 'full' "
            "adds the abstraction: per (cell, input) pair enabled, first and last (closed "
            "index box of the successor cells)."
        ),
    )
)


def _lower_closure_parts(result):
    if not all(hasattr(result, k) for k in ("inner", "sigma", "_lo", "_hi")):
        return None
    return result if _cellset_parts(result.inner) is not None else None


def _encode_lower_closure(result, level):
    arrays, meta = _encode_cellset(result.inner, level)
    arrays = {f"inner_{k}": v for k, v in arrays.items()}
    arrays["cells_lo"] = np.asarray(result._lo, float)
    # stored as built (the class keeps the next float below the upper bounds)
    arrays["cells_hi"] = np.nextafter(np.asarray(result._hi, float), np.inf)
    arrays["sigma"] = np.asarray(result.sigma, float)
    return arrays, {
        "type": type(result).__name__,
        "inner": meta,
        "monotone_origin": getattr(result, "monotone_origin", ""),
    }


def _decode_lower_closure(arrays, meta):
    from ..catalogue._helpers import LowerClosure

    inner = GridWinningSet(
        {k[len("inner_") :]: v for k, v in arrays.items() if k.startswith("inner_")},
        meta.get("inner"),
    )
    return LowerClosure(
        inner,
        (arrays["cells_lo"], arrays["cells_hi"]),
        arrays["sigma"],
        meta.get("monotone_origin", ""),
    )


register_codec(
    Codec(
        "lower_closure_grid",
        matches=lambda r: _lower_closure_parts(r) is not None,
        encode=_encode_lower_closure,
        decode=_decode_lower_closure,
        description=(
            "lower closure of the winning cells of a grid controller (R-0025): inner_* are "
            "the arrays of the grid_cells codec, cells_lo/cells_hi the boxes of the inner "
            "set used for witnesses, sigma the state signs of the order"
        ),
    )
)


# ----------------------------------------------------------------------------- keys


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


class _Unpickler(pickle.Unpickler):
    """Reads pickles written before modules moved (core change 7) with the new paths."""

    def find_class(self, module, name):
        return super().find_class(*new_location(module, name))


def _load_pickle(f):
    """``pickle.load`` that maps moved module paths (:mod:`ddma._moved`)."""
    return _Unpickler(f).load()


def _stable_repr(obj) -> str:
    """repr without memory addresses (functions, objects without a repr), arrays in
    full."""
    with np.printoptions(threshold=sys.maxsize, precision=17):
        # module paths as before the layout change (core change 7), so keys stay valid
        return old_paths(_ADDRESS.sub("", repr(obj)))


def _plain_options(options: Mapping[str, Any]) -> dict[str, Any]:
    def plain(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            return v.item()
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, Mapping):
            return {str(k): plain(x) for k, x in v.items()}
        return v

    return {k: plain(v) for k, v in options.items() if k not in EXECUTION_OPTIONS}


def benchmark_fingerprint(benchmark) -> str:
    """Digest of an entry's sets, specification and setup (addresses removed). The
    dynamics enter the key through the data digest (:func:`data_digest`)."""
    setup = {k: v for k, v in dict(getattr(benchmark, "setup", {})).items() if k != "sampled"}
    parts = [
        _stable_repr(dict(getattr(benchmark, "sets", {}))),
        _stable_repr(getattr(benchmark, "spec", None)),
        _stable_repr(setup),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def knowledge_fingerprint(benchmark) -> str:
    """Digest of the prior knowledge the harness declares for an entry
    (:func:`~ddma.comparison.knowledge`: signs, Jacobian, disturbance and flow bounds).
    Functions in it (a growth bound) enter by name only: when one changes, raise the
    methods' versions or recompute with ``refresh``."""
    from ..catalogue._knowledge import knowledge

    try:
        k = knowledge(benchmark)
    except Exception as exc:  # no knowledge could be built: the key says so
        return f"error:{type(exc).__name__}"
    return hashlib.sha256(_stable_repr(k).encode()).hexdigest()[:16]


def data_digest(context) -> str:
    """Digest of the shared data draw of a context (``context.data()``), computed once per
    context."""
    d = getattr(context, "_store_data_digest", None)
    if d is None:
        h = hashlib.sha256()
        for a in context.data():
            a = np.ascontiguousarray(a)
            h.update(str((a.dtype.str, a.shape)).encode())
            h.update(a.tobytes())
        d = h.hexdigest()[:16]
        context._store_data_digest = d
    return d


def key_components(method, context, *, method_version: str | None = None) -> dict[str, Any]:
    """What determines a run's result (the key is their digest). ``method_version``
    replaces the registered method's version (for imported runs)."""
    b = context.benchmark
    budget = context.budget
    sampled = dict(b.setup.get("sampled") or {})
    return {
        "format": STORE_FORMAT,
        "method": method.name,
        "method_version": str(
            getattr(method, "version", "1") if method_version is None else method_version
        ),
        "method_parameters": _stable_repr(dict(method.parameters)),
        "task": method.task,
        "benchmark": b.id,
        "benchmark_fingerprint": benchmark_fingerprint(b),
        "knowledge": knowledge_fingerprint(b),
        "sampled": _stable_repr(sampled),
        "n_data": budget.n_data,
        "cells": budget.cells,
        "n_test": budget.n_test,
        "seed": budget.seed,
        "options": _plain_options(budget.options),
        "data": data_digest(context),
        # only when set, so that the keys of runs stored without a limit stay valid
        **({} if budget.max_samples is None else {"max_samples": budget.max_samples}),
    }


def _limit(run) -> int | None:
    """The sample limit of a stored run (``None``: no limit)."""
    return None if run.budget is None else run.budget.max_samples


def run_key(method, context) -> str:
    """The key of ``method`` on the context's entry, budget and data (16 hex digits)."""
    return _digest(key_components(method, context))[:16]


# ----------------------------------------------------------------------------- provenance


def _git_commit() -> str | None:
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        commit = out.stdout.strip() if out.returncode == 0 else None
        if commit:
            dirty = subprocess.run(
                ["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return None


_PROVENANCE: dict[str, Any] | None = None


def provenance() -> dict[str, Any]:
    """Code and machine of this process: ddma version, git commit, Python, platform."""
    global _PROVENANCE
    if _PROVENANCE is None:
        from .. import __version__

        _PROVENANCE = {
            "ddma_version": __version__,
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.node(),
            "cpus": os.cpu_count(),
        }
    return dict(_PROVENANCE)


# ----------------------------------------------------------------------------- runs


def _run_state(run) -> dict[str, Any]:
    """A picklable state of a Run (its mapping proxies as dicts)."""
    b = run.budget
    return {
        "method": run.method,
        "benchmark": run.benchmark,
        "task": run.task,
        "status": run.status,
        "metrics": dict(run.metrics),
        "guarantee": run.guarantee,
        "representation": run.representation,
        "message": run.message,
        "budget": None
        if b is None
        else {
            "n_data": b.n_data,
            "cells": b.cells,
            "n_test": b.n_test,
            "seed": b.seed,
            "options": dict(b.options),
            "max_samples": b.max_samples,
        },
        "missing": tuple(run.missing),
        "access": run.access,
        "complexity": run.complexity,
        "method_version": run.method_version,
    }


def _run_from_state(state, pointwise=None, message=None):
    from types import MappingProxyType

    from ._core import Budget, Run

    s = dict(state)
    b = s.pop("budget")
    metrics = s.pop("metrics")
    if message is not None:
        s["message"] = message
    return Run(
        **s,
        metrics=MappingProxyType(dict(metrics)),
        budget=None if b is None else Budget(**b),
        pointwise=MappingProxyType(dict(pointwise or {})),
    )


@dataclass
class StoredRun:
    """One entry of a :class:`ResultStore`.

    ``info`` is the content of ``run.json``: the run record, ``key`` and its
    ``components``, ``provenance`` (code and machine), ``created`` (UTC), the ``files``
    kept, and ``imported_from`` for runs imported from a score file (no result kept).
    """

    path: Path
    info: dict[str, Any] = field(repr=False)

    @property
    def key(self) -> str:
        """The run key."""
        return self.info["key"]

    @property
    def method(self) -> str:
        """Method name."""
        return self.info["run"]["method"]

    @property
    def benchmark(self) -> str:
        """Benchmark ID."""
        return self.info["run"]["benchmark"]

    @property
    def has_result(self) -> bool:
        """Whether the whole result object is kept."""
        return (self.path / "result.pkl.gz").exists()

    def run(self):
        """The stored :class:`~ddma.comparison.Run` (with its per-test-point values),
        marked as loaded."""
        pointwise = self.pointwise()
        p = self.path / "run.pkl"
        if p.exists():
            with open(p, "rb") as f:
                state = _load_pickle(f)
        else:  # imported score file: rebuild what the JSON holds
            state = _state_from_json(self.info["run"])
        when = self.info.get("created", "")[:16].replace("T", " ")
        where = (self.info.get("provenance") or {}).get("machine") or "?"
        note = f"loaded from the result store (computed {when} UTC on {where})"
        msg = "; ".join(m for m in (state.get("message") or "", note) if m)
        return _run_from_state(state, pointwise, msg)

    def pointwise(self) -> dict[str, np.ndarray]:
        """Per-test-point values of the task's evaluation (empty if none were kept)."""
        p = self.path / "pointwise.npz"
        if not p.exists():
            return {}
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def result(self):
        """The whole result object as the method returned it (unpickled; needs ddma
        classes compatible with :attr:`info` ``provenance``). ``None`` if not kept."""
        p = self.path / "result.pkl.gz"
        if not p.exists():
            return None
        with gzip.open(p, "rb") as f:
            return _load_pickle(f)

    def portable(self, codec: str | None = None):
        """``(arrays, meta)`` of a portable form (the first one kept, or ``codec``), or
        ``None``."""
        forms = self.info.get("portable") or {}
        if not forms:
            return None
        name = codec or next(iter(forms))
        if name not in forms:
            return None
        with np.load(self.path / f"portable-{name}.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return arrays, forms[name]["meta"]

    def set(self):
        """An object with the result's capabilities for figures and criteria: the whole
        result if it loads, else the decoded portable form, else ``None``."""
        try:
            r = self.result()
        except Exception:  # classes changed since the run: fall back to the arrays
            r = None
        if r is not None:
            return r
        for name in self.info.get("portable") or {}:
            c = codecs().get(name)
            if c is not None and c.decode is not None:
                arrays, meta = self.portable(name)
                return c.decode(arrays, meta)
        return None


def _num(v):
    return float(v) if v in ("inf", "-inf", "nan") else v


def _state_from_json(d) -> dict[str, Any]:
    """Run state from a run as :meth:`Run.as_dict` writes it (score files)."""
    from ._core import Citation, GuaranteeSummary

    g = d.get("guarantee")
    guarantee = None
    if g:
        eps = g.get("epsilon", 0.0)
        guarantee = GuaranteeSummary(
            g["claim"],
            relation=g.get("relation"),
            confidence=g.get("confidence", 1.0),
            conditional=bool(g.get("conditional", False)),
            assumptions=tuple(g.get("assumptions") or ()),
            # the JSON keeps each source as its text; the key is kept whole
            sources=tuple(Citation(str(c)) for c in g.get("sources") or ()),
            relation_left=g.get("relation_left"),
            epsilon=[_num(x) for x in eps] if isinstance(eps, list) else _num(eps),
            delta=g.get("delta", 0.0),
            probability=g.get("probability", 1.0),
            two_sided=bool(g.get("two_sided", False)),
            unproven=bool(g.get("unproven", False)),
            results=tuple(g.get("results") or ()),
            time_scope=g.get("time_scope"),
        )
    b = d.get("budget")
    missing = d.get("missing")
    if missing is None and d.get("vacuous") and str(d["vacuous"]).startswith("the result lacks"):
        missing = tuple(x.strip() for x in d["vacuous"][len("the result lacks") :].split(","))
    return {
        "method": d["method"],
        "benchmark": d["benchmark"],
        "task": d["task"],
        "status": d["status"],
        "metrics": {k: _num(v) for k, v in d["metrics"].items()},
        "guarantee": guarantee,
        "representation": d.get("representation", ""),
        "message": d.get("message", ""),
        "budget": None if b is None else {**b, "options": dict(b.get("options") or {})},
        "missing": tuple(missing or ()),
        "access": d.get("access", "data"),
        "complexity": None,
        "method_version": str(d.get("method_version") or "1"),
    }


# ----------------------------------------------------------------------------- the store


class ResultStore:
    """A folder of stored comparison runs (see the module documentation).

    ``level``: what is kept of each new run (:data:`LEVELS`; default ``"set"``: scores,
    per-test-point values, and the computed set with its controller).
    ``max_fallback_bytes``: at level ``"set"``, a result that no codec knows is kept whole
    only if its compressed pickle is at most this size (default 5 MB). Pass a store to
    :func:`~ddma.comparison.compare` (``store=``) or :func:`~ddma.comparison.run_method`
    to load the runs already computed and to save the new ones. A stored run is reused
    whatever level it was stored at.
    """

    def __init__(self, root, *, level: str = "set", max_fallback_bytes: int = 5_000_000):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        self.root = Path(root).expanduser()
        self.level = level
        self.max_fallback_bytes = int(max_fallback_bytes)

    def __repr__(self):
        return f"ResultStore({str(self.root)!r})"

    def _dir(self, benchmark: str, method: str, key: str) -> Path:
        return self.root / _safe(benchmark) / _safe(method) / key

    # -- lookup

    def get(self, method, context) -> StoredRun | None:
        """The stored run of ``method`` on the context's entry, budget and data, or
        ``None``."""
        key = run_key(method, context)
        from ._core import run_label

        d = self._dir(run_label(context), method.name, key)
        return self._load(d)

    def _load(self, d: Path) -> StoredRun | None:
        p = d / "run.json"
        if not p.exists():
            return None
        info = json.loads(p.read_text())
        return StoredRun(d, info)

    def entries(self, benchmark: str | None = None, method: str | None = None) -> list[StoredRun]:
        """Every stored run (of one benchmark and/or method), oldest first."""
        if not self.root.exists():
            return []
        out = []
        for p in sorted(self.root.glob("*/*/*/run.json")):
            if any(part.startswith(".") for part in p.relative_to(self.root).parts):
                continue  # an entry being written (or left by a killed process)
            e = StoredRun(p.parent, json.loads(p.read_text()))
            if benchmark is not None and e.benchmark != benchmark:
                continue
            if method is not None and e.method != method:
                continue
            out.append(e)
        out.sort(key=lambda e: e.info.get("created", ""))
        return out

    def results(
        self,
        benchmark: str | None = None,
        method: str | None = None,
        *,
        max_samples: int | str | None = "any",
    ):
        """The stored runs as :class:`~ddma.comparison.Results` (tables, scores).

        ``max_samples``: only the runs with this sample limit (``None``: those without one).
        Tables read several runs of a method on one entry as repeated seeds, so runs of one
        entry with different limits raise ``ValueError`` unless one limit is chosen."""
        from ._core import Results

        runs = [e.run() for e in self.entries(benchmark, method)]
        if max_samples != "any":
            runs = [r for r in runs if _limit(r) == max_samples]
        limits: dict[str, set] = {}
        for r in runs:
            limits.setdefault(r.benchmark, set()).add(_limit(r))
        for name, found in limits.items():
            if len(found) > 1:
                raise ValueError(
                    f"stored runs on {name} have different sample limits "
                    f"({', '.join(sorted(map(str, found)))}): choose one with max_samples="
                )
        return Results(tuple(runs))

    # -- saving

    def put(self, run, outcome, context, method) -> StoredRun:
        """Save an ``ok`` run with its outcome (called by the harness)."""
        if run.status != "ok":
            raise ValueError("only ok runs are stored")
        components = key_components(method, context)
        key = _digest(components)[:16]
        final = self._dir(run.benchmark, run.method, key)
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.parent / f".tmp-{key}-{uuid.uuid4().hex[:8]}"
        tmp.mkdir()
        try:
            files = []
            with open(tmp / "run.pkl", "wb") as f:
                pickle.dump(_run_state(run), f, protocol=pickle.HIGHEST_PROTOCOL)
            files.append("run.pkl")
            notes = []
            portable = {}
            result = outcome.result
            if self.level != "scores" and run.pointwise:
                np.savez_compressed(
                    tmp / "pointwise.npz",
                    **{k: np.asarray(v) for k, v in run.pointwise.items()},
                )
                files.append("pointwise.npz")
            if self.level != "scores" and result is not None:
                for c in _CODECS.values():
                    try:
                        if not c.matches(result):
                            continue
                        arrays, meta = c.encode(result, self.level)
                    except Exception as exc:
                        notes.append(f"codec {c.name} failed: {type(exc).__name__}: {exc}")
                        continue
                    np.savez_compressed(tmp / f"portable-{c.name}.npz", **arrays)
                    files.append(f"portable-{c.name}.npz")
                    portable[c.name] = {"meta": dict(meta), "description": c.description}
                if self.level == "full" or not portable:
                    try:
                        blob = gzip.compress(
                            pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL), 6
                        )
                    except Exception as exc:  # e.g. a closure: keep the run, say why
                        notes.append(f"result not kept: {type(exc).__name__}: {exc}")
                    else:
                        if self.level == "full" or len(blob) <= self.max_fallback_bytes:
                            (tmp / "result.pkl.gz").write_bytes(blob)
                            files.append("result.pkl.gz")
                        else:
                            notes.append(
                                f"result not kept: {_size(len(blob))} compressed, above "
                                f"the {_size(self.max_fallback_bytes)} limit of level "
                                "'set' and no codec knows its type"
                            )
            info = {
                "format": STORE_FORMAT,
                "key": key,
                "components": components,
                "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "provenance": provenance(),
                "result_type": None
                if outcome.result is None
                else f"{type(outcome.result).__module__}.{type(outcome.result).__qualname__}",
                "level": self.level,
                "files": files,
                "portable": portable,
                "notes": notes,
                "run": run.as_dict(),
            }
            (tmp / "run.json").write_text(json.dumps(info, indent=2, default=str))
            old = None
            if final.exists():  # recomputed (refresh): set the old entry aside first
                old = final.parent / f".old-{key}-{uuid.uuid4().hex[:8]}"
                os.replace(final, old)
            try:
                os.replace(tmp, final)
            except OSError:
                if old is not None and not final.exists():
                    os.replace(old, final)  # keep the old entry rather than none
                    old = None
                raise
            finally:
                if old is not None:
                    shutil.rmtree(old, ignore_errors=True)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        return StoredRun(final, info)

    # -- reuse without rerunning

    def reevaluate(self, entry: StoredRun, context=None):
        """Evaluate the stored set again with its task's *current* evaluation (new
        metrics or criteria, no rerun of the method). Uses :meth:`StoredRun.set` (the
        whole result, else a decoded set form). Returns the run with the new task metrics
        (the method's own metrics and run time kept)."""
        from types import MappingProxyType

        from .. import benchmarks as _bm
        from ._core import _TASKS, POINTWISE, Budget, Context, Outcome

        result = entry.set()
        if result is None:
            raise ValueError(f"{entry.path}: no set was kept; the run must be redone")
        old = entry.run()
        if context is None:
            b = old.budget or Budget()
            context = Context(_bm.get(old.benchmark.removesuffix(".all_times")), b)
        task = _TASKS[old.task]
        out = Outcome(old.guarantee, result)
        # keep the method's own metrics and run time; the task's come from the new run
        values = {k: v for k, v in old.metrics.items() if k not in set(task.metrics)}
        new = dict(task.evaluate(context.benchmark, out, context))
        pointwise = dict(new.pop(POINTWISE, None) or {})
        values.update(new)
        from dataclasses import replace

        from ._between import scope_between
        from ._core import _scoped

        return replace(
            old,
            guarantee=scope_between(_scoped(old.guarantee, context.benchmark), context.benchmark),
            metrics=MappingProxyType(values),
            pointwise=MappingProxyType(pointwise or dict(old.pointwise)),
            message=old.message + "; task metrics re-evaluated from the stored result",
        )

    # -- import and archive

    def import_json(
        self, path, *, note: str = "", assume_current_version: bool = False
    ) -> list[StoredRun]:
        """Import the ``ok`` runs of a JSON file written by ``--json`` (scores only: no
        set is kept, so figures and set-based criteria need a rerun). The key is rebuilt
        from the run's method version (``method_version`` in the file), its budget and
        the current entry; runs whose method or entry is no longer registered are
        skipped. A file written before method versions were recorded is refused unless
        ``assume_current_version`` (then the runs are filed under the method's current
        version: only right if the method has not changed since)."""
        from .. import benchmarks as _bm
        from ._core import Budget, Context, get_method

        data = json.loads(Path(path).read_text())
        out = []
        for d in data.get("runs", []):
            if d.get("status") != "ok":
                continue
            try:
                method = get_method(d["method"])
                bench = _bm.get(d["benchmark"].removesuffix(".all_times"))
            except (KeyError, ValueError):
                continue
            version = d.get("method_version")  # absent in files written before PR 66
            if version is None:
                if not assume_current_version:
                    raise ValueError(
                        f"{path}: run of {d['method']} has no method_version (written "
                        "before versions were recorded); pass assume_current_version=True "
                        "(--assume-current-version) if the method has not changed since"
                    )
                version = method.version
            b = d.get("budget") or {}
            budget = Budget(
                n_data=b.get("n_data", 10_000),
                cells=b.get("cells", 20),
                n_test=b.get("n_test", 20_000),
                seed=b.get("seed", 0),
                options=b.get("options") or {},
                max_samples=b.get("max_samples"),
            )
            ctx = Context(bench, budget)
            components = key_components(method, ctx, method_version=version)
            key = _digest(components)[:16]
            final = self._dir(d["benchmark"], d["method"], key)
            if (final / "run.json").exists():
                out.append(self._load(final))
                continue
            final.mkdir(parents=True, exist_ok=True)
            info = {
                "format": STORE_FORMAT,
                "key": key,
                "components": components,
                "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "provenance": {
                    "imported": True,
                    **{k: data[k] for k in data if k not in ("runs", "dominance")},
                },
                "imported_from": str(path),
                "import_note": note,
                "result_type": None,
                "level": "scores",
                "files": [],
                "portable": {},
                "notes": ["imported score file: no result kept"],
                "run": d,
            }
            (final / "run.json").write_text(json.dumps(info, indent=2, default=str))
            out.append(StoredRun(final, info))
        return out

    def pack(self, path, *, benchmark: str | None = None, method: str | None = None) -> Path:
        """Write the stored runs (of one benchmark and/or method) to a ``.tar`` archive
        (the files are already compressed)."""
        path = Path(path)
        with tarfile.open(path, "w") as tar:
            for e in self.entries(benchmark, method):
                tar.add(e.path, arcname=str(e.path.relative_to(self.root)))
        return path

    def unpack(self, path) -> list[StoredRun]:
        """Add the runs of an archive written by :meth:`pack` (existing entries kept)."""
        self.root.mkdir(parents=True, exist_ok=True)
        added = []
        with tarfile.open(path, "r") as tar:
            members = [m for m in tar.getmembers() if m.isfile() or m.isdir()]
            for m in members:
                parts = Path(m.name).parts
                if Path(m.name).is_absolute() or ".." in parts or len(parts) < 3:
                    raise ValueError(f"unsafe or unexpected path in archive: {m.name}")
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                if hasattr(tarfile, "data_filter"):  # Python 3.10.12+, 3.11.4+, 3.12
                    tar.extractall(tmp, members=members, filter="data")
                else:  # the paths were checked above
                    tar.extractall(tmp, members=members)
                for p in sorted(Path(tmp).glob("*/*/*/run.json")):
                    rel = p.parent.relative_to(tmp)
                    dest = self.root / rel
                    if dest.exists():
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(p.parent), dest)
                    added.append(self._load(dest))
        return added

    def summary(self) -> str:
        """One line per stored run: benchmark, method, key, size, date, result kept."""
        lines = []
        for e in self.entries():
            size = sum(f.stat().st_size for f in e.path.iterdir() if f.is_file())
            kept = ", ".join(e.info.get("portable") or ())
            if e.has_result:
                kept = ", ".join(x for x in (kept, "whole result") if x)
            kept = kept or "scores only"
            lines.append(
                f"{e.benchmark:26s} {e.method:48s} {e.key} {_size(size):>8s} "
                f"{e.info.get('created', '')[:10]} {kept}"
            )
        return "\n".join(lines)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def _size(n: int) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return str(n)


def as_store(store) -> ResultStore | None:
    """``store`` as a :class:`ResultStore` (a path is opened)."""
    if store is None or isinstance(store, ResultStore):
        return store
    return ResultStore(store)


__all__ = [
    "Codec",
    "EXECUTION_OPTIONS",
    "GridWinningSet",
    "LEVELS",
    "ResultStore",
    "STORE_FORMAT",
    "StoredRun",
    "as_store",
    "benchmark_fingerprint",
    "codecs",
    "data_digest",
    "key_components",
    "knowledge_fingerprint",
    "provenance",
    "register_codec",
    "register_execution_option",
    "run_key",
]
