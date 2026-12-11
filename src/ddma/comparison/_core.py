"""Records, registries and the runner of the comparison harness (roadmap item M0.6).

Design (new, not from a published source): a *method* is a function that takes a benchmark
entry and a :class:`Context` (the shared data and the size of the run) and returns an
:class:`Outcome`: the method's own metrics, a summary of its guarantee, and the result
object with whatever *capabilities* it has (``bounds``, ``contains``, ``safe_input``, ...).
A *task* names what is computed ("model", "invariant_set", ...) and owns the metrics that
are estimated the same way for every method from those capabilities. Methods are compared
within a task, on the same benchmark, with the same data.

Nothing here assumes boxes, a partition, a relation or a deterministic guarantee: a method
without a relation reports a guarantee with another claim, a data-driven method reports its
confidence :math:`1 - \\beta` over the draw of the data (not the violation level
:math:`\\delta` of a stochastic relation), and a set of any shape only needs ``contains``.
"""

from __future__ import annotations

import copyreg
import math
import os
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np

# the core record (roadmap M1.1), which replaced the harness's provisional Citation class
from ..core.guarantees import Citation


# The records keep their mappings read-only (MappingProxyType), which pickle cannot copy by
# default; runs are sent between processes by compare(workers=...), so pickle them as a new
# read-only view of a plain copy.
def _read_only(d: dict) -> MappingProxyType:
    """A read-only view of ``d`` (rebuilds a pickled ``MappingProxyType``)."""
    return MappingProxyType(d)


copyreg.pickle(MappingProxyType, lambda m: (_read_only, (dict(m),)))

# ----------------------------------------------------------------------------- records


@dataclass(frozen=True)
class ComplexityStep:
    """The cost of one step of a method (building the model, one query, the abstraction,
    the synthesis, ...), in O-notation.

    - ``step``: what is counted (``"build"``, ``"query"``, ``"abstraction"``, ...).
    - ``cost``: the bound as text, in the symbols of :data:`COMPLEXITY_SYMBOLS` (e.g.
      ``"O(K log|Q| + |Q|)"``).
    - ``source``: where it is stated; ``None`` when ddma derived it (new, unproven).
    - ``note``: what the bound leaves out or assumes (e.g. a factor held fixed).
    """

    step: str
    cost: str
    source: Citation | None = None
    note: str = ""

    @property
    def unproven(self) -> bool:
        """True when the bound is ddma's own derivation (no published source)."""
        return self.source is None

    def describe(self) -> str:
        """One line: ``step cost [source]`` or ``step cost [derived, new, unproven]``."""
        where = str(self.source) if self.source is not None else "derived, new, unproven"
        return f"{self.step} {self.cost} [{where}]"


@dataclass(frozen=True)
class Complexity:
    """Computational complexity of a method: one :class:`ComplexityStep` per step.

    A non-numeric criterion of the cost family: shown with the scores, never ranked
    (bounds in O-notation of different methods are not comparable in general). Each step
    cites the source that states it; a step ddma derived itself has no source and is
    marked new and unproven (project rule 4).
    """

    steps: tuple[ComplexityStep, ...]

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps:
            raise ValueError("Complexity needs at least one step")

    @property
    def unproven(self) -> bool:
        """True when some step has no published source."""
        return any(s.unproven for s in self.steps)

    def describe(self) -> str:
        """All steps with their sources, separated by ``"; "``."""
        return "; ".join(s.describe() for s in self.steps)

    def as_list(self) -> list[dict[str, Any]]:
        """The steps as plain dictionaries (JSON-ready)."""
        return [
            {
                "step": s.step,
                "cost": s.cost,
                "source": None if s.source is None else str(s.source),
                "note": s.note,
                "unproven": s.unproven,
            }
            for s in self.steps
        ]

    def short(self) -> str:
        """All steps without sources; a derived step is marked ``†``."""
        return "; ".join(f"{s.step} {s.cost}" + ("†" if s.unproven else "") for s in self.steps)


#: Symbols of the complexity bounds (ddma notation, Concepts page): ``K`` data points,
#: ``n`` dimension of the map's argument z (state and input), ``n_x`` state dimension,
#: ``m`` outputs, ``|Q|`` cells
#: of the state (or argument) partition, ``|P|`` input cells, ``K_j`` cells along axis j,
#: ``|V|`` grid vertices, ``|Delta|`` transitions of an abstraction.
COMPLEXITY_SYMBOLS = (
    "K: data points; n: dimension of z = (x, u); n_x: state dimension; m: outputs; "
    "|Q|: state (or argument) "
    "cells; |P|: input cells; K_j: cells along axis j; |V|: grid vertices; C_max: largest "
    "category of data points, M: candidate corners (monotone envelope); B: boxes kept "
    "(embedding envelope); N_lp, N_w: sampled pairs of the two estimation steps"
)


@dataclass(frozen=True)
class GuaranteeSummary:
    """What a method's result is worth, in a form every method can fill.

    A flat summary of the core ``Guarantee`` record of the interface spec (roadmap M1.1),
    enough to compare guarantees in a table:

    - ``claim``: what is asserted, e.g. ``"model_containment"`` (the model contains every
      value the system can take), ``"specification_satisfied"`` (every safety result,
      controlled invariance included), ``"relation_holds"``,
      ``"reach_set_inclusion"``, ``"value_bounds"``, or ``"none"`` (no guarantee).
    - ``relation``: the abstraction relation the result rests on, if any
      (e.g. ``"alternating_simulation"``); ``None`` when the method states none.
    - ``confidence``: :math:`1 - \\beta` over the draw of the data; ``1.0`` is
      deterministic, ``None`` means no number can be given (e.g. an uncertified estimate
      in the chain). It is not the violation level :math:`\\delta` of an
      :math:`(\\varepsilon, \\delta)` stochastic relation, which belongs to the relation
      (core ``Precision``, roadmap M1.1), not to the confidence.
    - ``conditional``: ``True`` if the claim rests on an assumption that is not certified
      (estimated without a formal bound).
    - ``assumptions``: names of the assumptions, e.g. ``("monotone", "disturbance_bounds")``.
    - ``sources``: where the claim and what it rests on are proven (for a summary of a
      core guarantee, the union over its chain); empty means new and unproven.
    - ``relation_left``: ``"abstract"`` or ``"concrete"``, the system written on the left of
      the relation symbol (core ``Relation.left``). A bare kind cannot tell an upper from a
      lower abstraction (Saoud et al. 2026, Thm. 2), so give it with every ``relation``.
    - ``epsilon``, ``delta``: the relation's precision (core ``Precision``); 0 is exact.
    - ``two_sided``: the inverse relation holds too (a bisimulation of the kind).
    - ``unproven``: the claim rests on a step with no published proof even though sources
      are given (e.g. an adaptation of a cited proof); :attr:`status` is then
      ``"new_unproven"``.
    - ``results``: theory-register IDs (``docs/theory/index.md``) the claim rests on, as
      in :attr:`ddma.core.Guarantee.results`.

    :meth:`from_guarantee` fills it from a core :class:`ddma.core.Guarantee`.
    """

    claim: str
    relation: str | None = None
    confidence: float | None = 1.0
    conditional: bool = False
    assumptions: tuple[str, ...] = ()
    sources: tuple[Citation, ...] = ()
    relation_left: str | None = None
    epsilon: Any = 0.0
    delta: float = 0.0
    two_sided: bool = False
    unproven: bool = False
    results: tuple[str, ...] = ()

    def __post_init__(self):
        from ..core.guarantees import _results

        object.__setattr__(self, "results", _results(self.results))
        if self.relation_left not in (None, "abstract", "concrete"):
            raise ValueError("relation_left must be None, 'abstract' or 'concrete'")
        if self.relation is None and self.relation_left is not None:
            raise ValueError("relation_left needs a relation")

    @classmethod
    def from_guarantee(cls, guarantee, relation=None) -> GuaranteeSummary:
        """The summary of a core :class:`ddma.core.Guarantee`.

        ``relation`` is the :class:`ddma.core.Relation` the result rests on, if any; by
        default the relation of the first ``RelationHolds`` claim in the chain
        (``guarantee.chain()``: the guarantee and those it depends on). ``assumptions``,
        ``confidence``, ``sources``, ``results`` and ``unproven`` cover the whole chain:
        ``sources`` and ``results`` are the unions (in chain order, each once) over the
        guarantees of the chain and their assumptions, and ``unproven`` says that some
        guarantee of the chain is new, unproven.
        """
        chain = guarantee.chain()
        if relation is None:
            for g in chain:
                relation = getattr(g.claim, "relation", None)
                if relation is not None:
                    break
        assumptions = guarantee.all_assumptions()
        sources = [c for g in chain for c in g.sources]
        sources += [a.source for a in assumptions if getattr(a, "source", None) is not None]
        prec = None if relation is None else relation.precision
        eps = 0.0 if prec is None else prec.epsilon
        return cls(
            claim=guarantee.claim.kind,
            relation=None if relation is None else relation.kind,
            confidence=guarantee.overall_confidence(),
            conditional=guarantee.conditional(),
            assumptions=tuple(a.name for a in assumptions),
            sources=tuple(dict.fromkeys(Citation(s.key, s.location) for s in sources)),
            relation_left=None if relation is None else relation.left,
            epsilon=eps.tolist() if hasattr(eps, "tolist") else eps,
            delta=0.0 if prec is None else float(prec.delta),
            two_sided=False if relation is None else bool(relation.two_sided),
            unproven=any(g.status == "new_unproven" for g in chain),
            results=tuple(dict.fromkeys(r for x in (*chain, *assumptions) for r in x.results)),
        )

    @property
    def status(self) -> str:
        """``"published"`` when a source is given and ``unproven`` is False,
        ``"new_unproven"`` otherwise."""
        return "published" if self.sources and not self.unproven else "new_unproven"

    @property
    def kind(self) -> str:
        """``"deterministic"``, ``"probabilistic"``, ``"conditional"`` or ``"none"``."""
        if self.claim == "none":
            return "none"
        if self.conditional or self.confidence is None:
            return "conditional"
        return "deterministic" if self.confidence == 1.0 else "probabilistic"

    def describe(self) -> str:
        """One line for tables: claim, kind, confidence, and whether it is unproven."""
        if self.kind == "none":
            return "none"
        s = f"{self.claim} ({self.kind}"
        if self.kind == "probabilistic":
            s += f", 1-beta = {self.confidence:g}"
        if self.status == "new_unproven":
            s += ", new, unproven"
        return s + ")"


#: Kinds of criterion (the criteria decision doc, Principle "Label the criterion type"):
#: ``semantic`` depends only on the behaviour of the result (two results with the same
#: behaviour tie), ``representation`` on its data structure, ``cost`` on the resources used.
CRITERION_KINDS = ("semantic", "representation", "cost")


@dataclass(frozen=True)
class Family:
    """A family of criteria (soundness, tightness, cost, ...); the set of families is open
    (:func:`register_family`).

    ``gate=True`` marks a family whose criteria decide whether a run may be ranked at all
    (soundness: a refuted run is reported but never ranked) instead of being traded against
    the other criteria.
    """

    name: str
    description: str
    gate: bool = False


@dataclass(frozen=True)
class Metric:
    """A quantity reported by the harness; with a family and an order it is a *criterion*
    used to rank methods (:meth:`Results.dominance`).

    - ``better``: ``"lower"``, ``"higher"`` or ``None`` (no order: a count or a property).
    - ``estimated``: a Monte Carlo estimate (it then depends on ``Budget.n_test`` and the
      seed).
    - ``family``: name of a registered :class:`Family` (``""``: a plain metric, never
      ranked).
    - ``kind``: one of :data:`CRITERION_KINDS` (``""`` for a plain metric).
    - ``rtol``, ``atol``: two values ``a``, ``b`` count as a tie when
      ``|a - b| <= max(atol, rtol * max(|a|, |b|))`` (for noisy quantities such as times).
    - ``order``: for values that are only partially ordered (an ordinal guarantee
      strength, a pair (epsilon, confidence), ...): ``order(a, b)`` returns ``1`` if ``a``
      is better, ``-1`` if worse, ``0`` if equal and ``None`` if incomparable. It replaces
      ``better`` (and the tolerances) when given.
    - ``soft``: a criterion that is not fully trusted (a noisy measurement such as a wall
      time). Over several seeds it compares means, and a dominance verdict that holds
      only because of soft criteria is marked as such (:class:`PairVerdict`).
    - ``use_in_dominance``: ``False`` for a criterion that is shown in the score table
      (:attr:`scored`) but takes no part in the dominance relation (e.g. ``mu`` on a
      method's own region, which rewards declining hard regions; the dominance relation
      uses ``mu_common`` instead, criteria decision doc, D2).

    A metric is *ranked* (:attr:`ranked`) when its family is not a gate, it has an
    order and ``use_in_dominance`` holds. Which metrics a run has is decided by its task,
    from the capabilities of the result, so a criterion only compares the runs that report
    it.
    """

    name: str
    description: str
    unit: str = ""
    better: str | None = None
    estimated: bool = False
    family: str = ""
    kind: str = ""
    rtol: float = 0.0
    atol: float = 0.0
    order: Callable[[Any, Any], int | None] | None = None
    soft: bool = False
    use_in_dominance: bool = True

    def __post_init__(self):
        if self.better not in (None, "lower", "higher"):
            raise ValueError(f"metric {self.name!r}: better must be 'lower', 'higher' or None")
        if self.kind and self.kind not in CRITERION_KINDS:
            raise ValueError(f"metric {self.name!r}: kind must be one of {CRITERION_KINDS}")
        if self.rtol < 0 or self.atol < 0:
            raise ValueError(f"metric {self.name!r}: tolerances must be >= 0")

    @property
    def scored(self) -> bool:
        """Whether the metric is a criterion shown in the score table: its family is not a
        gate and it has an order."""
        fam = _FAMILIES.get(self.family)
        return (
            fam is not None and not fam.gate and (self.better is not None or self.order is not None)
        )

    @property
    def ranked(self) -> bool:
        """Whether the metric is a criterion of the dominance relation (:attr:`scored` and
        ``use_in_dominance``)."""
        return self.scored and self.use_in_dominance

    def compare(self, a, b) -> int | None:
        """``1`` if value ``a`` is better than ``b``, ``-1`` if worse, ``0`` if they tie,
        ``None`` if incomparable (or the metric has no order)."""
        if self.order is not None:
            return self.order(a, b)
        if self.better is None:
            return None
        a, b = float(a), float(b)
        if math.isnan(a) or math.isnan(b):
            return None
        if a == b:
            return 0
        if math.isfinite(a) and math.isfinite(b):
            if abs(a - b) <= max(self.atol, self.rtol * max(abs(a), abs(b))):
                return 0
        s = 1 if a > b else -1
        return s if self.better == "higher" else -s


#: A criterion is a :class:`Metric` with a family (criteria decision doc, D3).
Criterion = Metric


@dataclass(frozen=True)
class Budget:
    """The size of one run, shared by all methods on a benchmark.

    - ``n_data``: number of transitions (or map samples) drawn for the methods.
    - ``cells``: cells per axis for methods that work on a grid (ignored by the others).
    - ``n_test``: Monte Carlo sample size of the estimated metrics.
    - ``seed``: seed of the data and of the test points.
    - ``options``: further per-benchmark settings (open). Execution options, left out of
      the stored run key: ``workers``, ``timing_repeats``, and ``blas_threads`` (threads of
      NumPy's and SciPy's linear algebra during the run, default 1; ``None`` leaves the
      library's own setting, usually all cores; see :func:`ddma.threads.blas_threads`).
    """

    n_data: int = 10_000
    cells: int = 20
    n_test: int = 20_000
    seed: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))

    def __hash__(self):
        # options is a mapping (unhashable); equal budgets need equal hashes, so leave it
        # out rather than normalise arbitrary option values
        return hash((self.n_data, self.cells, self.n_test, self.seed, len(self.options)))


class Context:
    """The harness's context of one entry: the budget and the shared data. Methods get a
    :class:`MethodContext` of it, the tasks' evaluation the context itself.

    A continuous-time entry is replaced by its sampled version (:func:`sampled_entry`), so
    that ``context.benchmark`` is what every method and task of the run sees.

    :meth:`data` returns the same draw to every method that asks for the same number of
    samples, so methods are compared on identical data.
    """

    def __init__(self, benchmark, budget: Budget):
        self.benchmark = sampled_entry(benchmark, budget)
        self.budget = budget
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def data(self, n: int | None = None):
        """``(X, U, Xnext)`` drawn as the source did (see ``Benchmark.sample_data``).

        For a static map, ``X`` has no columns, ``U`` holds the regressors ``z`` and
        ``Xnext`` the values. ``n`` defaults to ``budget.n_data``. One draw of
        ``budget.n_data`` samples is shared by every method; ``n`` smaller than that returns
        its first ``n`` rows (the rows are independent, so this is a random subsample), and
        a larger ``n`` makes a separate draw. The arrays are read-only.
        """
        n = self.budget.n_data if n is None else int(n)
        size = max(n, self.budget.n_data)
        if size not in self._cache:
            rng = np.random.default_rng([self.budget.seed, size])
            arrays = self.benchmark.sample_data(rng, size)
            for a in arrays:
                a.flags.writeable = False
            self._cache[size] = arrays
        return tuple(a[:n] for a in self._cache[size])

    @property
    def sampling(self):
        """How :meth:`data` draws (a :class:`ddma.core.Sampling`), without drawing: i.i.d.
        points with the entry's data law, or None when the entry produces no data (then
        :meth:`data` raises the reason)."""
        if not hasattr(self, "_sampling"):
            try:
                rec = self.benchmark.data_sampling()
                rec = rec.replace(note="; ".join(filter(None, (
                    rec.note, "one shared draw; a smaller n takes its first rows")))
                )  # fmt: skip
            except Exception:  # the entry draws no data; ctx.data() reports why
                rec = None
            self._sampling = rec
        return self._sampling

    def transitions(self, n: int | None = None):
        """:meth:`data` as a :class:`ddma.core.TransitionData` with its :attr:`sampling`
        record (the same arrays)."""
        from ..core.data import TransitionData

        X, U, Xn = self.data(n)
        return TransitionData(X, U, Xn, sampling=self.sampling)

    def rng(self, purpose: str) -> np.random.Generator:
        """A generator seeded by ``budget.seed`` and ``purpose`` (same for every method)."""
        return np.random.default_rng([self.budget.seed, *map(ord, purpose)])


#: Purposes of the random streams the tasks use for their test points; a method's
#: :meth:`MethodContext.rng` refuses them, so a method cannot regenerate the test points.
EVALUATION_PURPOSES = frozenset(
    {
        "model-test",
        "model-vertices",
        "invariance-test",
        "invariance-vertices",
        "invariance-boundary",
        "invariance-margin",
        "simulator-disturbance",
        "reach-test",
        "reach-vertices",
        "reach-disturbance",
        "reach-disturbance-vertices",
    }
)


#: Key under which :attr:`Task.evaluate` returns per-test-point values (see
#: :attr:`Run.pointwise`).
POINTWISE = "pointwise"

#: Information tracks of a method (:func:`register`): ``"data"`` sees the data, sets,
#: specification and declared knowledge; ``"simulator"`` may also query the true system at
#: states and inputs of its choice, with disturbances it neither chooses nor sees
#: (:attr:`MethodView.simulate`); ``"model"`` sees the true system itself.
ACCESS = ("data", "simulator", "model")


class MethodView:
    """What a method sees of a benchmark entry: no test points, and no simulator unless the
    method is registered on the model track.

    A method on the ``"data"`` track (the default) gets the data (through
    :class:`MethodContext`), the sets, the specification and the declared prior knowledge,
    never the true system (M1 review, finding H6). A method on the ``"model"`` track also
    gets ``system``, the entry's true system (model-based methods, e.g. abstractions of a
    known model); its runs are marked as such in the results, so the tracks are not
    mixed up. A method on the ``"simulator"`` track gets ``simulate(x, u)``: one observed
    successor per row of ``x`` (states) and ``u`` (inputs), with a disturbance drawn from the
    entry's noise by the harness (methods that choose where to sample, as with a black-box
    simulator or an experiment, e.g. [ajeleye2023datadriven]). The view
    has ``id``, ``catalogue_id``, ``title``, ``source``, ``tags``, ``sets``, ``spec``,
    ``time`` (the time domain, so :func:`ddma.core.is_discrete_time` and
    :func:`ddma.core.is_static_map` work on it), ``n_x``, ``n_u`` (the signature's
    dimensions; 0 for a static map) and ``knowledge`` (:func:`knowledge` of the entry,
    declared by the harness; ``None`` if its factory failed, so that :func:`knowledge`
    raises again for the methods that read it). ``sets`` leaves out the harness's
    evaluation box ``"X_eval"``. Python cannot hide the entry from a determined caller
    (nor the seed, which is a small integer): the view states what a method may use, and
    is a convention, not a sandbox.
    """

    __slots__ = ("id", "catalogue_id", "title", "source", "tags", "sets", "spec", "time",
                 "n_x", "n_u", "knowledge", "access", "system", "simulate")  # fmt: skip

    def __init__(self, benchmark, access: str = "data", rng: np.random.Generator | None = None):
        from ._knowledge import knowledge

        sys_ = benchmark.system
        for name in ("id", "catalogue_id", "title", "source", "tags", "spec"):
            object.__setattr__(self, name, getattr(benchmark, name))
        # the evaluation box of an unbounded safe set is the harness's, not the method's
        sets = {k: v for k, v in benchmark.sets.items() if k != "X_eval"}
        object.__setattr__(self, "sets", MappingProxyType(sets))
        object.__setattr__(self, "time", sys_.time)
        object.__setattr__(self, "n_x", int(getattr(sys_, "n_x", 0) or 0))
        object.__setattr__(self, "n_u", int(getattr(sys_, "n_u", 0) or 0))
        try:
            k = knowledge(benchmark)
        except Exception:  # a failing factory fails only the methods that read knowledge
            k = None
        object.__setattr__(self, "knowledge", k)
        object.__setattr__(self, "access", access)
        if access == "model":
            object.__setattr__(self, "system", sys_)
        if access in ("simulator", "model") and hasattr(sys_, "step"):
            object.__setattr__(self, "simulate", _simulator(benchmark, rng))

    def __getattr__(self, name):
        if name == "system":
            raise AttributeError(
                f"a method on the {self.access!r} track does not see the true system; "
                "register it with access='model' if it is model-based"
            )
        if name == "simulate":
            raise AttributeError(
                f"a method on the {self.access!r} track cannot query the system; register it "
                "with access='simulator' if it chooses its own sample points"
            )
        raise AttributeError(name)

    def __setattr__(self, name, value):
        raise AttributeError("MethodView is read-only")

    def __repr__(self):
        return f"MethodView({self.id!r})"


def _simulator(benchmark, rng):
    """``simulate(x, u, w=None)`` for the simulator track: successors of the rows of ``x``
    under the rows of ``u`` (one input row is used for every state), each with a disturbance
    drawn from the entry's noise with ``rng`` (the harness's stream
    ``"simulator-disturbance"``). A method that sets the disturbance itself, as an
    experiment where w is an input (e.g. [kazemi2024datadriven], Alg. 1), passes ``w``
    (rows, or one row for all); it must lie in the support of the entry's disturbance."""
    system = benchmark.system
    rng = np.random.default_rng() if rng is None else rng

    def simulate(x, u, w=None):
        x = np.atleast_2d(np.asarray(x, float))
        u = np.atleast_2d(np.asarray(u, float))
        if u.shape[0] == 1 and x.shape[0] > 1:
            u = np.repeat(u, x.shape[0], axis=0)
        if w is not None:
            n_w = int(getattr(system, "n_w", 0) or 0)
            if n_w == 0:
                raise ValueError("this entry has no disturbance input")
            w = np.broadcast_to(np.asarray(w, float), (x.shape[0], n_w))
            W = benchmark.noise.process
            if not np.all(np.asarray(W.contains(w), bool)):
                raise ValueError("w must lie in the support of the entry's disturbance")
            return system.step(x, u, np.array(w))
        if getattr(system, "n_w", 0):
            w = np.asarray(benchmark.noise.sample(rng, x.shape[0]), float)
            return system.step(x, u, w)
        return system.step(x, u)

    return simulate


#: How to sample a continuous-time entry, per entry ID: ``make(system, tau) ->`` a
#: discrete-time system (:func:`register_sampler`); entries without one use
#: ``system.discretize(tau)``.
_SAMPLERS: dict[str, Callable[[Any, float], Any]] = {}


def register_sampler(benchmark_id: str, make: Callable[[Any, float], Any]) -> None:
    """Set how the harness samples the continuous-time entry ``benchmark_id``:
    ``make(system, tau)`` returns a discrete-time system with period ``tau``. For entries
    whose vector field defeats the default (classical Runge-Kutta steps with input and
    disturbance held constant, :meth:`ddma.core.ContinuousTimeSystem.discretize`), e.g. a
    right-hand side that jumps."""
    _SAMPLERS[benchmark_id] = make


def sampled_entry(benchmark, budget: Budget | None = None):
    """The entry as the harness runs it: a continuous-time entry is replaced by its
    time-``tau`` sampled system, with ``tau`` from ``budget.options["tau"]``, else the
    period the source sampled with (``setup["tau"]``). Other entries, and continuous-time
    entries without a period, are returned unchanged.

    The sampled entry keeps the ID, sets and specification, gains the tag ``"sampled"``
    and ``setup["sampled"]`` (period and sampler). Its system holds the input and the
    disturbance constant over a period (a modelling choice of ddma; see
    :meth:`ddma.core.ContinuousTimeSystem.discretize`), so the tasks' one-step checks test
    the sampled system, not the behaviour between samples.
    """
    from ..core import is_continuous_time

    if not is_continuous_time(benchmark.system):
        return benchmark
    options = {} if budget is None else budget.options
    tau = options.get("tau", benchmark.setup.get("tau"))
    if tau is None:
        return benchmark
    tau = float(tau)
    make = _SAMPLERS.get(benchmark.id)
    if make is None:
        substeps = int(options.get("substeps", 10))
        system = benchmark.system.discretize(tau, substeps)
        how = f"classical Runge-Kutta, {substeps} steps per period"
    else:
        system = make(benchmark.system, tau)
        how = getattr(make, "__doc__", "") or "the entry's sampler"
        how = how.strip().split("\n")[0]
    setup = dict(benchmark.setup)
    setup["sampled"] = {"tau": tau, "sampler": how}
    return replace(
        benchmark, system=system, setup=setup, tags=frozenset(benchmark.tags) | {"sampled"}
    )


class MethodContext:
    """What a method gets besides the :class:`MethodView`: the shared data, its budget
    without the seed, and random streams of its own.

    - :meth:`data`: as :meth:`Context.data` (the same draw for every method);
      :meth:`transitions` and :attr:`sampling`: the same draw as a record, and how it was
      drawn;
    - ``budget``: the run's :class:`Budget` with ``seed=None`` (the seed also fixes the
      test points);
    - :meth:`rng`: as :meth:`Context.rng`, but the purposes of the tasks' test points
      (:data:`EVALUATION_PURPOSES`) are refused.
    """

    __slots__ = ("_ctx", "budget")

    def __init__(self, context: Context):
        from dataclasses import replace

        object.__setattr__(self, "_ctx", context)
        object.__setattr__(self, "budget", replace(context.budget, seed=None))

    def __setattr__(self, name, value):
        raise AttributeError("MethodContext is read-only")

    def data(self, n: int | None = None):
        """``(X, U, Xnext)``: see :meth:`Context.data`."""
        return self._ctx.data(n)

    def transitions(self, n: int | None = None):
        """The same data as a :class:`ddma.core.TransitionData` with the record of how they
        were drawn (:meth:`Context.transitions`)."""
        return self._ctx.transitions(n)

    @property
    def sampling(self):
        """How the shared data are drawn (:attr:`Context.sampling`)."""
        return self._ctx.sampling

    def rng(self, purpose: str) -> np.random.Generator:
        """A generator for ``purpose``, the same for every method; the purposes of the test
        points are refused."""
        if purpose in EVALUATION_PURPOSES:
            raise ValueError(f"the purpose {purpose!r} is reserved for the test points")
        return self._ctx.rng(purpose)


# ----------------------------------------------------------------------------- capabilities
# The result object of an Outcome is evaluated through optional capabilities, each its own
# Protocol (M0 review, finding M5). None is required; a task uses those it needs and a result
# that has none of them is reported without the task's metrics. Box-valued and static forms
# are fast paths, not the contract: the reserved general forms keep room for zonotope or GP
# models, controllers that carry the abstract state, and output feedback.


@runtime_checkable
class BoxBounds(Protocol):
    """Model capability, box form: ``bounds(z) -> (lo, hi)``, rows of ``z``, each (N, m)."""

    def bounds(self, z):
        """Lower and upper bounds (N, m) at the rows of z."""
        ...


@runtime_checkable
class ValueSet(Protocol):
    """Model capability, general form (reserved; no task uses it yet): ``value_set(z)`` is
    a set (``ddma.core.SetLike``) containing every value at the point ``z``."""

    def value_set(self, z):
        """A set containing every value at z."""
        ...


@runtime_checkable
class Membership(Protocol):
    """Set capability: ``contains(x)``, one boolean per row of ``x``."""

    def contains(self, x):
        """One boolean per row of x."""
        ...


@runtime_checkable
class StaticController(Protocol):
    """Controller capability, static full-state fast path: ``safe_input(x)`` gives one
    certified input at the state ``x`` (or None outside the set)."""

    def safe_input(self, x):
        """One certified input at x, or None."""
        ...


@runtime_checkable
class BatchController(Protocol):
    """Optional fast path of :class:`StaticController`: ``safe_inputs(x)`` gives the
    certified inputs at all rows of ``x`` in one call, as ``(u, has)`` with ``u`` of shape
    (len(x), n_u) and ``has`` a boolean per row (``False`` where :meth:`safe_input` would
    give ``None`` or no input). Row ``i`` must equal ``safe_input(x[i])`` exactly where
    ``has[i]``; the comparison then checks all states at once
    (:func:`ddma.comparison.certified_inputs`)."""

    def safe_inputs(self, x):
        """``(u, has)`` for the rows of x."""
        ...


@runtime_checkable
class ControllerProvider(Protocol):
    """Controller capability, general form (reserved; no task uses it yet):
    ``controller()`` returns a controller object that may carry its own state (e.g. the
    abstract state, Reissig et al. 2017, Sec. IV) or act on measured outputs."""

    def controller(self):
        """A controller object."""
        ...


@dataclass
class Outcome:
    """What a method's run function returns.

    - ``guarantee``: :class:`GuaranteeSummary` of the result.
    - ``result``: the method's result object; the task evaluates it through its optional
      capabilities (:class:`BoxBounds` for a model, :class:`Membership` and
      :class:`StaticController` for an invariant set; :class:`ValueSet` and
      :class:`ControllerProvider` are reserved general forms). ``None`` if the method gives
      none.
    - ``metrics``: what only the method knows: ``n_samples`` (data actually used),
      ``representation_size`` (cells, corners, boxes, ...), abstraction sizes, partial
      times, ...
    - ``representation``: what one unit of ``representation_size`` is (``"cells"``, ...).
    - ``notes``: free text shown with the run.
    - ``record``: the method's full record (core change 2): a
      :class:`ddma.core.Abstraction` (concrete system, abstract system, relation,
      guarantees, method), a :class:`ddma.core.NoRecord` stating why there is none, or a
      zero-argument callable returning one of them (called by the harness after the run
      time is measured, so building the record does not count as run time). Every
      registered method gives one (tests/test_method_records.py).
    """

    guarantee: GuaranteeSummary
    result: Any = None
    metrics: dict[str, Any] = field(default_factory=dict)
    representation: str = ""
    notes: tuple[str, ...] = ()
    record: Any = None


@dataclass(frozen=True)
class Method:
    """A registered method.

    - ``name``: unique name, e.g. ``"ddma.partitioned_simulating_map"``.
    - ``task``: what it computes (a key of :func:`tasks`).
    - ``run``: ``run(view, context) -> Outcome`` (:class:`MethodView`,
      :class:`MethodContext`).
    - ``applies``: ``applies(view) -> str | None``: ``None`` if the method can run on
      the entry, else the reason it cannot (shown in the results).
    - ``sources``: where the method is published (empty: new, unpublished).
    - ``parameters``: fixed settings of this registration (shown in the results).
    - ``description``: one line.
    - ``access``: its information track (:data:`ACCESS`): ``"data"`` (default),
      ``"simulator"`` (may query the system at points of its choice, ``view.simulate``) or
      ``"model"`` (sees the true system, :class:`MethodView`).
    - ``complexity``: its :class:`Complexity` (``None``: not given yet).
    - ``version``: version of the method's behaviour (default ``"1"``); part of the key
      of stored runs (:class:`~ddma.comparison.ResultStore`), so raise it whenever a
      change can change the method's results, else stored runs are reused.
    - ``data_needs``: what the method needs of the shared data (a
      :class:`ddma.core.DataNeeds`, e.g. :data:`ddma.core.INDEPENDENT_DRAWS` for a
      confidence level over the draw); checked against :attr:`Context.sampling` before
      the method runs, and the run is not applicable when they are not met. None: the
      method states no need (it uses no shared data, or any true transitions will do).
    """

    name: str
    task: str
    run: Callable[[Any, Any], Outcome]
    applies: Callable[[Any], str | None]
    sources: tuple[Citation, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    access: str = "data"
    complexity: Complexity | None = None
    version: str = "1"
    data_needs: Any = None


@dataclass(frozen=True)
class Task:
    """What is computed, and how its shared metrics are estimated.

    - ``evaluate(benchmark, outcome, context) -> dict`` computes the task's metrics from
      the outcome's result, the same way for every method.
    - ``metrics`` lists the names it may return (keys of :func:`metrics`).
    - ``applies(benchmark) -> str | None``: whether the task can be evaluated on the entry
      at all (``None``) or why not. It is checked before the method's own ``applies``, so a
      method need not repeat the task's structural needs (time domain, specification kind,
      sets).
    - ``capabilities``: the capability protocols the result must have for ``evaluate``; a
      result without them (or ``None``) is reported as ``ok`` without the task's metrics,
      marked vacuous (:attr:`Run.vacuous`), with a note saying which capability is
      missing.
    - ``vacuous(metrics) -> str | None``: why the result certifies nothing (no test point
      in the set, a model bounded at no test point), else ``None``. Shown with the
      guarantee. It rests on the test sample: a tiny non-empty set can be missed.
    - ``refuted(metrics) -> str | None``: the counterexamples the metrics found against a
      deterministic claim, else ``None``. Shown with the guarantee (and only applied to
      deterministic guarantees: a probabilistic one may fail with a small probability).
    - ``evaluate`` may also return, under the key :data:`POINTWISE`, a mapping from names
      to arrays of per-test-point values (NaN where undefined); they go to
      :attr:`Run.pointwise`, not to the metrics, and feed the common-region criteria
      (:class:`~ddma.comparison.CommonRegionCriterion`). The test points must depend on
      the budget only (seed, ``n_test``), so that runs of one seed share them.
    - ``notes(benchmark) -> tuple[str, ...]``: notes on the entry shown with every ok run
      of the task (e.g. that its safe set is trivially invariant). Not given to methods.
    """

    name: str
    description: str
    evaluate: Callable[[Any, Outcome, Context], dict[str, Any]]
    metrics: tuple[str, ...] = ()
    applies: Callable[[Any], str | None] | None = None
    capabilities: tuple[type, ...] = ()
    vacuous: Callable[[Mapping[str, Any]], str | None] | None = None
    refuted: Callable[[Mapping[str, Any]], str | None] | None = None
    notes: Callable[[Any], tuple[str, ...]] | None = None


@dataclass(frozen=True)
class Run:
    """One method on one benchmark.

    ``status`` is ``"ok"``, ``"not_applicable"`` or ``"error"`` (``message`` says why).
    ``metrics`` merges the method's own metrics, the task's metrics and ``runtime_s`` (wall
    time of the method's run function, without the evaluation; the mean over
    ``Budget.options["timing_repeats"]`` runs on the same data when that is above 1).
    ``missing`` names the task capabilities the result lacks (the run is then vacuous,
    without task metrics). ``pointwise`` holds per-test-point values of the task's
    evaluation (name -> array over the test points, NaN where undefined; see
    :data:`POINTWISE`), used by the common-region criteria; it is not written to JSON.
    ``complexity`` is the method's :class:`Complexity` when it ran; ``method_version``
    its :attr:`Method.version`. ``record`` is the :class:`ddma.core.RecordSummary` of the
    outcome's record (``None`` when the method gave none, or for a run loaded from a
    store); it is not written to JSON.
    """

    method: str
    benchmark: str
    task: str
    status: str
    metrics: Mapping[str, Any] = field(default_factory=dict)
    guarantee: GuaranteeSummary | None = None
    representation: str = ""
    message: str = ""
    budget: Budget | None = None
    missing: tuple[str, ...] = ()
    access: str = "data"
    pointwise: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    complexity: Complexity | None = field(default=None, repr=False, compare=False)
    method_version: str = "1"
    record: Any = field(default=None, repr=False, compare=False)

    @property
    def vacuous(self) -> str | None:
        """Why the result certifies nothing (e.g. ``"no test point in the set"``, or a
        missing capability), else ``None``; decided by the task from the metrics
        (:attr:`Task.vacuous`)."""
        if self.status == "ok" and self.missing:
            return f"the result lacks {', '.join(self.missing)}"
        t = _TASKS.get(self.task)
        if self.status != "ok" or t is None or t.vacuous is None:
            return None
        return t.vacuous(self.metrics)

    @property
    def refuted(self) -> str | None:
        """The counterexamples found against a deterministic guarantee (e.g.
        ``"invariance_violation_rate_boundary = 0.002"``), else ``None``."""
        t = _TASKS.get(self.task)
        g = self.guarantee
        if self.status != "ok" or t is None or t.refuted is None or g is None:
            return None
        if g.kind != "deterministic":
            return None
        return t.refuted(self.metrics)

    def guarantee_label(self) -> str:
        """The guarantee's one-line description, followed by ``vacuous: ...`` and
        ``refuted: ...`` when they apply (the table's guarantee column)."""
        if self.guarantee is None:
            return ""
        s = self.guarantee.describe()
        flags = [
            f"{k}: {v}" for k, v in (("vacuous", self.vacuous), ("refuted", self.refuted)) if v
        ]
        return s + ("; " + "; ".join(flags) if flags else "")

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary (JSON-ready) of the run."""
        g = self.guarantee
        return {
            "method": self.method,
            "method_version": self.method_version,
            "benchmark": self.benchmark,
            "task": self.task,
            "access": self.access,
            "status": self.status,
            "message": self.message,
            "vacuous": self.vacuous,
            "refuted": self.refuted,
            "missing": list(self.missing),
            "metrics": {k: _plain(v) for k, v in self.metrics.items()},
            "representation": self.representation,
            "guarantee": None
            if g is None
            else {
                "claim": g.claim,
                "relation": g.relation,
                "relation_left": g.relation_left,
                "epsilon": _plain(g.epsilon),
                "delta": g.delta,
                "two_sided": g.two_sided,
                "kind": g.kind,
                "confidence": g.confidence,
                "conditional": g.conditional,
                "assumptions": list(g.assumptions),
                "sources": [str(c) for c in g.sources],
                "status": g.status,
                "unproven": g.unproven,
                "results": list(g.results),
            },
            "budget": None
            if self.budget is None
            else {
                "n_data": self.budget.n_data,
                "cells": self.budget.cells,
                "n_test": self.budget.n_test,
                "seed": self.budget.seed,
                "options": {k: _plain(v) for k, v in self.budget.options.items()},
            },
        }


def _plain(v):
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    elif isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


# ----------------------------------------------------------------------------- registries

_METHODS: dict[str, Method] = {}
_TASKS: dict[str, Task] = {}
_METRICS: dict[str, Metric] = {}
_FAMILIES: dict[str, Family] = {}


def register_family(family: Family) -> Family:
    """Add a criterion family (names are unique). The built-in families are ``soundness``
    (a gate), ``guarantee``, ``coverage``, ``tightness``, ``outcome`` and ``cost``; any
    package may add its own."""
    if family.name in _FAMILIES and _FAMILIES[family.name] != family:
        raise ValueError(f"family {family.name!r} is already registered differently")
    _FAMILIES[family.name] = family
    return family


def families() -> dict[str, Family]:
    """Registered criterion families by name."""
    return dict(_FAMILIES)


def register_metric(metric: Metric, *, replace_existing: bool = False) -> Metric:
    """Add a metric (or criterion) to the table of known metrics (names are unique; with
    ``replace_existing`` a metric of the same name is replaced, e.g. to change a
    criterion's family, order or tolerances); its family, if any, must be registered
    first."""
    if metric.family and metric.family not in _FAMILIES:
        raise ValueError(
            f"metric {metric.name!r}: unknown family {metric.family!r}; "
            f"known: {sorted(_FAMILIES)} (register_family adds one)"
        )
    if metric.name in _METRICS and _METRICS[metric.name] != metric and not replace_existing:
        raise ValueError(f"metric {metric.name!r} is already registered differently")
    _METRICS[metric.name] = metric
    return metric


def register_task(task: Task) -> Task:
    """Add a task (names are unique); its metrics must be registered first."""
    unknown = [m for m in task.metrics if m not in _METRICS]
    if unknown:
        raise ValueError(f"task {task.name!r} uses unregistered metrics {unknown}")
    if task.name in _TASKS and _TASKS[task.name] != task:
        raise ValueError(f"task {task.name!r} is already registered")
    _TASKS[task.name] = task
    return task


def register(
    name: str,
    task: str,
    *,
    applies: Callable[[Any], str | None] | None = None,
    sources: Sequence[Citation] = (),
    parameters: Mapping[str, Any] | None = None,
    description: str = "",
    replace_existing: bool = False,
    access: str = "data",
    complexity: Complexity | None = None,
    version: str = "1",
    data_needs: Any = None,
):
    """Decorator that registers ``run(view, context) -> Outcome`` as a method.

    ``run`` and ``applies`` get a :class:`MethodView` of the entry (sets, specification,
    declared knowledge; no simulator) and a :class:`MethodContext` (the shared data, the
    budget without its seed), not the benchmark record. ``access="model"`` puts the method
    on the model track: its view also has ``system``, the true system, and its runs are
    marked (``Run.access``, ``(model)`` after the name in tables). ``access="simulator"``
    puts it on the simulator track: its view has ``simulate(x, u)`` (successors at states
    and inputs it chooses, with disturbances drawn by the harness), marked ``(simulator)``.
    Data-driven methods
    stay on the default ``"data"`` track; a benchmark or comparison may then use only one
    track when that compares its methods better. ``complexity``: the method's
    :class:`Complexity`, each step cited (or marked derived), shown with the scores.
    ``version``: raise it whenever a change can change the method's results; stored runs
    (:class:`~ddma.comparison.ResultStore`) of another version are not reused.
    ``data_needs``: what the method needs of the shared data (:attr:`Method.data_needs`).

    One call per method (roadmap M0.6: "adding a method is one registration call")::

        @register("mylab.my_method", task="invariant_set",
                  applies=lambda b: None if "monotone" in b.tags else "needs monotone",
                  sources=[Citation("mykey2025", "Thm. 2")])
        def _(view, ctx):
            X, U, Xn = ctx.data()
            ...
            return Outcome(GuaranteeSummary("specification_satisfied", ...), result=my_set)

    The task's own ``applies`` (:attr:`Task.applies`: e.g. a discrete-time system with a
    safety specification and a box safe set for ``"invariant_set"``) is checked first, so
    ``applies`` only states what the method needs beyond the task; it defaults to "applies
    to every entry the task applies to". If ``applies`` raises, the run is reported as an
    error. The decorated function is returned unchanged.
    """

    if task not in _TASKS:
        raise ValueError(f"unknown task {task!r}; known: {sorted(_TASKS)}")
    if access not in ACCESS:
        raise ValueError(f"unknown access {access!r}; known: {ACCESS}")

    def deco(run):
        if name in _METHODS and not replace_existing:
            raise ValueError(f"method {name!r} is already registered")
        _METHODS[name] = Method(
            name=name,
            task=task,
            run=run,
            applies=applies or (lambda b: None),
            sources=tuple(sources),
            parameters=MappingProxyType(dict(parameters or {})),
            description=description or (run.__doc__ or "").strip().split("\n")[0],
            access=access,
            complexity=complexity,
            version=str(version),
            data_needs=data_needs,
        )
        return run

    return deco


def unregister(name: str) -> None:
    """Remove a method (mainly for tests)."""
    _METHODS.pop(name)


def methods(task: str | None = None) -> list[Method]:
    """Registered methods (of one task), sorted by name."""
    return [_METHODS[k] for k in sorted(_METHODS) if task is None or _METHODS[k].task == task]


def get_method(name: str) -> Method:
    """The registered method ``name``."""
    try:
        return _METHODS[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; known: {sorted(_METHODS)}") from None


_all_methods = methods


def tasks() -> dict[str, Task]:
    """Registered tasks by name."""
    return dict(_TASKS)


def metrics() -> dict[str, Metric]:
    """Registered metrics by name."""
    return dict(_METRICS)


#: Same as :func:`register_metric` (a criterion is a metric with a family).
register_criterion = register_metric


def retire_criterion(name: str) -> Metric:
    """Stop ranking by criterion ``name``: it stays a reported metric, without a family
    (so tables and old results still show it). Returns the retired record; register it
    again (``replace_existing=True``) to restore it. A metric a task still lists cannot
    be removed, only retired."""
    old = _METRICS[name]
    if not old.scored:
        raise ValueError(f"metric {name!r} is not a criterion")
    _METRICS[name] = replace(old, family="", kind="")
    return old


def criteria() -> dict[str, Metric]:
    """Registered ranked criteria by name (:attr:`Metric.ranked`)."""
    return {k: m for k, m in _METRICS.items() if m.ranked}


# ----------------------------------------------------------------------------- runner


class NotApplicable(Exception):
    """Raised by a method's ``run`` when it does not apply with this budget (e.g. a grid too
    large for a slow method in the quick preset); the run is reported as not applicable with
    the exception's message. Applicability that depends only on the entry belongs in the
    method's ``applies``."""


def run_method(
    method: Method | str,
    benchmark,
    budget: Budget | None = None,
    *,
    context: Context | None = None,
    raise_errors: bool = False,
    store=None,
    refresh: bool = False,
) -> Run:
    """Run one method on one benchmark entry and evaluate it with its task.

    ``benchmark`` is a ``ddma.benchmarks.Benchmark`` record (or an ID). ``context`` lets
    several methods share one data draw; it is created from ``budget`` when omitted.
    Errors are caught and reported as ``status="error"`` unless ``raise_errors``.

    ``store``: a :class:`~ddma.comparison.ResultStore` (or a folder): a run stored with the
    same key (method and its version, entry, budget, data; see
    :func:`~ddma.comparison.run_key`) is loaded instead of computed, and a new ``ok`` run
    is saved. ``refresh=True`` computes and saves again even if the run is stored.
    """
    from .. import benchmarks as _bm
    from ._store import as_store

    if isinstance(method, str):
        method = get_method(method)
    if isinstance(benchmark, str):
        benchmark = _bm.get(benchmark)
    if context is None:
        context = Context(benchmark, budget or Budget())
    elif context.benchmark.id != benchmark.id:
        raise ValueError(f"the context is for {context.benchmark.id!r}, not for {benchmark.id!r}")
    store = as_store(store)
    if store is None:
        return _run_method(method, context, raise_errors)[0]
    if not refresh and _not_applicable(method, context) is None:
        # only runs that can apply are looked up: the key needs the data draw
        try:
            stored = store.get(method, context)
        except Exception:  # e.g. no data draw for the entry: run (and report) as usual
            if raise_errors:
                raise
            stored = None
        if stored is not None:
            return _loaded(stored.run(), budget=context.budget)
    run, outcome = _run_method(method, context, raise_errors)
    if run.status == "ok":
        try:
            store.put(run, outcome, context, method)
        except Exception as exc:  # a failing save must not lose the computed run
            if raise_errors:
                raise
            run = replace(run, message=f"{run.message}; not stored: {type(exc).__name__}: {exc}")
    return run


def _loaded(run: Run, budget: Budget) -> Run:
    """A stored run, with a note when its run time was measured with other execution
    options than asked for now (``workers``, ``timing_repeats``, ``blas_threads``: not part
    of the key)."""
    from ._store import EXECUTION_OPTIONS

    then = dict(run.budget.options) if run.budget is not None else {}
    now = dict(budget.options)
    # options whose absence means a value other than None (runs stored before blas_threads
    # existed ran on the library's threads but read as the default here)
    defaults = {"blas_threads": 1}
    diff = sorted(
        k
        for k in EXECUTION_OPTIONS
        if k in then or k in now
        if then.get(k, defaults.get(k)) != now.get(k, defaults.get(k))
    )
    if not diff:
        return run
    was = ", ".join(f"{k}={then.get(k)!r}" for k in diff)
    return replace(
        run, message=f"{run.message}; runtime_s was measured with {was}, not as asked now"
    )


def _not_applicable(method: Method, context: Context) -> str | None:
    """Why the method or its task does not apply to the context's entry (``None`` if it
    applies, or if the check itself fails: the run then reports the error)."""
    benchmark = context.benchmark
    task = _TASKS[method.task]
    try:
        reason = None if task.applies is None else task.applies(benchmark)
        if reason is None:
            view = MethodView(benchmark, method.access, context.rng("simulator-disturbance"))
            reason = method.applies(view)
            if reason is None and method.data_needs is not None and context.sampling:
                # entries without a data record fail in ctx.data() as before
                unmet = method.data_needs.check_sampling(context.sampling)
                if unmet:
                    reason = f"data: {'; '.join(unmet)}"
    except Exception:
        return None
    return reason


def _run_method(method: Method, context: Context, raise_errors: bool):
    """(Run, Outcome or None) of one method on the context's entry.

    Runs with ``Budget.options["blas_threads"]`` BLAS threads (default 1): faster for the
    small matrices of the benchmarks, the same on every machine whatever its core count,
    and it does not fight other processes (the thread count can change the last digits of
    BLAS sums).
    """
    from ..threads import blas_threads

    with blas_threads(context.budget.options.get("blas_threads", 1)):
        return _run_method_body(method, context, raise_errors)


def _run_method_body(method: Method, context: Context, raise_errors: bool):
    """:func:`_run_method` without the BLAS thread limit."""
    benchmark = context.benchmark  # sampled when the entry is continuous time
    budget = context.budget
    base = {
        "method": method.name,
        "benchmark": benchmark.id,
        "task": method.task,
        "access": method.access,
        "complexity": method.complexity,
        "method_version": method.version,
    }
    task = _TASKS[method.task]
    notes: list[str] = []
    pointwise: dict[str, Any] = {}
    try:
        reason = None if task.applies is None else task.applies(benchmark)
        if reason is not None:
            reason = f"task {task.name!r}: {reason}"
        else:
            view = MethodView(benchmark, method.access, context.rng("simulator-disturbance"))
            reason = method.applies(view)
            if reason is None and method.data_needs is not None and context.sampling:
                # entries without a data record fail in ctx.data() as before
                unmet = method.data_needs.check_sampling(context.sampling)
                if unmet:
                    reason = f"data: {'; '.join(unmet)}"
        if reason is not None:
            return Run(**base, status="not_applicable", message=reason, budget=budget), None
        t0 = time.perf_counter()
        out = method.run(view, MethodContext(context))
        dt = time.perf_counter() - t0
        repeats = int(budget.options.get("timing_repeats", 1))
        if repeats > 1:
            # wall time is noisy: run again on the same data and keep the mean (the
            # result of the first run is the one evaluated)
            for _ in range(repeats - 1):
                t0 = time.perf_counter()
                method.run(view, MethodContext(context))
                dt += time.perf_counter() - t0
            dt /= repeats
        if not isinstance(out, Outcome):
            raise TypeError(f"{method.name} returned {type(out).__name__}, not Outcome")
        record = None
        if out.record is not None:
            from ..core.builders import summarize_record

            try:  # a record that fails to build must not lose the computed run
                if callable(out.record):
                    out.record = out.record()
                record = summarize_record(out.record)
            except Exception as exc:
                if raise_errors:
                    raise
                out.record = None
                notes.append(f"record not built: {type(exc).__name__}: {exc}")
        values = dict(out.metrics)
        values["runtime_s"] = dt
        missing = tuple(c.__name__ for c in task.capabilities if not isinstance(out.result, c))
        if missing:
            notes.append(
                f"no task metrics: the result lacks the capabilities {', '.join(missing)} "
                f"that the {task.name!r} task evaluates"
            )
        else:
            values.update(task.evaluate(benchmark, out, context))
            pointwise = dict(values.pop(POINTWISE, None) or {})
        if task.notes is not None:
            notes.extend(task.notes(benchmark))
        sampled = benchmark.setup.get("sampled")
        if sampled is not None:
            notes.append(
                f"continuous-time entry sampled with period {sampled['tau']:g} "
                f"({sampled['sampler']}); input and disturbance held constant over a period"
            )
    except NotApplicable as exc:  # applicability that depends on the budget
        return Run(**base, status="not_applicable", message=str(exc), budget=budget), None
    except Exception as exc:  # reported, so that one failing method does not stop the rest
        if raise_errors:
            raise
        msg = f"{type(exc).__name__}: {exc}"
        return (
            Run(
                **base,
                status="error",
                message=msg + "\n" + traceback.format_exc(),
                budget=budget,
            ),
            None,
        )
    return Run(
        **base,
        status="ok",
        metrics=MappingProxyType(values),
        guarantee=out.guarantee,
        representation=out.representation,
        message="; ".join((*out.notes, *notes)),
        budget=budget,
        missing=missing,
        pointwise=MappingProxyType(pointwise),
        record=record,
    ), out


def compare(
    benchmarks: Sequence | None = None,
    methods: Sequence | None = None,
    budgets: Mapping[str, Budget] | Budget | None = None,
    *,
    preset: str = "quick",
    raise_errors: bool = False,
    progress: Callable[[Run], None] | None = None,
    seeds: Sequence[int] | None = None,
    store=None,
    refresh: bool | Sequence[str] = False,
    workers: int | None = None,
) -> Results:
    """Run every method on every benchmark entry (all against all).

    ``benchmarks``: entries or IDs (default: all of ``ddma.benchmarks``). ``methods``:
    :class:`Method` objects or names (default: all registered). ``budgets``: one
    :class:`Budget` for all entries or a mapping from ID to budget; entries not in the
    mapping use the preset (``"quick"``, the CI size, or ``"full"``) from
    :func:`default_budget`. All methods on one entry share one data draw.

    ``seeds``: run everything once per seed (the budget's ``seed`` replaced), so that the
    tables show the spread over data draws and test points: :meth:`Results.table` then
    gives the median and the range of each metric (M1 review, finding H5). By default
    each entry runs once with its budget's seed.

    ``store``: a :class:`~ddma.comparison.ResultStore` or a folder. Runs already stored
    are loaded, not recomputed (their messages say so), and new ``ok`` runs are saved.
    ``refresh``: ``True`` recomputes (and saves again) every run, a list of method names
    only those.

    ``workers``: run the entries in this many separate processes (``0``: one per CPU core;
    ``None`` or ``1``: one after the other in this process). Each entry is still run by one
    process, with all its methods on its one data draw, and the runs come back in the usual
    order (``progress`` is called once an entry is done). The cores are shared among the
    workers, so the linear-algebra library (BLAS) of each worker uses fewer threads; its
    sums can then round differently in the last digits (relative 1e-8 seen on the 270-state
    ISS entries; the same happens between machines with different core counts). ddma's own
    kernels give the same bits for any number of threads. The measured times change too.
    The processes are started fresh (``spawn``), so with workers the benchmarks must be
    given by ID (or left out), the methods must be found by name after
    ``import ddma.comparison`` (the built-ins, or methods registered when ddma is imported),
    and a script that calls this needs the usual ``if __name__ == "__main__":`` guard.
    """
    from .. import benchmarks as _bm
    from ._store import as_store

    store = as_store(store)
    if seeds is not None:
        seeds = [int(x) for x in seeds]
        if not seeds:
            raise ValueError("seeds must name at least one seed")
    entries = [_bm.get(b) if isinstance(b, str) else b for b in (benchmarks or _bm.ids())]
    ms = [get_method(m) if isinstance(m, str) else m for m in (methods or _all_methods())]
    if isinstance(refresh, str):
        refresh = [refresh]
    if not isinstance(refresh, bool):
        refresh = set(refresh)
        unknown = refresh - {m.name for m in ms}
        if unknown:
            raise ValueError(f"refresh names methods that are not compared: {sorted(unknown)}")

    def budget_of(b):
        if isinstance(budgets, Budget):
            return budgets
        return (budgets or {}).get(b.id) or default_budget(b.id, preset)

    if workers is not None and workers != 1:
        return _compare_in_processes(
            benchmarks,
            entries,
            ms,
            budget_of,
            workers,
            raise_errors,
            progress,
            seeds,
            store,
            refresh,
        )
    runs = []
    for b in entries:
        budget = budget_of(b)
        for seed in [budget.seed] if seeds is None else seeds:
            ctx = Context(b, replace(budget, seed=seed))
            for m in ms:
                again = refresh is True or (not isinstance(refresh, bool) and m.name in refresh)
                r = run_method(
                    m, b, context=ctx, raise_errors=raise_errors, store=store, refresh=again
                )
                runs.append(r)
                if progress is not None:
                    progress(r)
    return Results(tuple(runs))


def _compare_in_processes(
    benchmarks, entries, ms, budget_of, workers, raise_errors, progress, seeds, store, refresh
) -> Results:
    """:func:`compare` with one task per entry, in ``workers`` fresh processes."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    workers = int(workers)
    if workers < 0:
        raise ValueError(f"workers must be 0 (one per core), 1 or more, not {workers}")
    if benchmarks is not None and not all(isinstance(b, str) for b in benchmarks):
        raise ValueError("compare(workers=...) needs the benchmarks by ID")
    names = [m.name for m in ms]
    for m in ms:
        if get_method(m.name) is not m:
            raise ValueError(
                f"compare(workers=...) needs registered methods; {m.name!r} is not the "
                "registered method of that name"
            )
    if not isinstance(refresh, bool):
        refresh = sorted(refresh)
    if workers == 0:
        workers = os.cpu_count() or 1
    workers = max(1, min(workers, len(entries)))
    jobs = [(b.id, names, budget_of(b), raise_errors, seeds, store, refresh) for b in entries]
    runs: list[Run] = []
    ctx = multiprocessing.get_context("spawn")
    # the cores are shared among the workers: each worker limits its thread pools (OpenMP,
    # BLAS) to its share when it starts; more threads than cores slow everything down a lot
    # (busy-waiting threads). Each run then uses Budget.options["blas_threads"] (default 1).
    from ..threads import init_worker_threads

    share = max(1, (os.cpu_count() or 1) // workers)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=init_worker_threads,
        initargs=(share,),
    ) as pool:
        futures = [pool.submit(_compare_one_entry, job) for job in jobs]
        for fut in futures:
            part = fut.result()
            runs.extend(part)
            if progress is not None:
                for r in part:
                    progress(r)
    return Results(tuple(runs))


def _compare_one_entry(job) -> tuple[Run, ...]:
    """One entry of :func:`_compare_in_processes`, run in a worker process."""
    entry_id, names, budget, raise_errors, seeds, store, refresh = job
    try:
        for name in names:
            get_method(name)
    except KeyError as e:
        raise ValueError(
            "compare(workers=...) needs methods that are registered when ddma.comparison is "
            f"imported; a fresh worker process does not know one: {e}"
        ) from None
    res = compare(
        [entry_id],
        names,
        budget,
        raise_errors=raise_errors,
        seeds=seeds,
        store=store,
        refresh=refresh,
    )
    return res.runs


#: input points per axis of the vehicle maze entries: the 0.3 grid of the sources
#: (Reissig et al. 2017, Sec. IX-A; Ajeleye et al. 2023 and Kazemi et al. 2024, eta_u = 0.3)
_MAZE_INPUTS = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9)
_COURSE_INPUTS = (-0.9, -0.45, 0.0, 0.45, 0.9)  # vehicle_maze.COURSE_INPUTS

#: Budgets per benchmark entry: "quick" runs in CI in seconds, "full" is closer to the
#: experiments of the sources (minutes). Entries without a line use ``Budget()``.
PRESETS: dict[str, dict[str, Budget]] = {
    "quick": {
        "scalar_map_tac": Budget(n_data=10_000, cells=20, n_test=5_000, options={"margin": 0.01}),
        "scalar_map_thesis": Budget(
            n_data=10_000, cells=20, n_test=5_000, options={"margin": 0.01}
        ),
        "acc2d_l4dc": Budget(n_data=2_000, cells=20, n_test=20_000),
        "lotka_volterra_2d": Budget(
            n_data=2_000,
            cells=20,
            n_test=20_000,
            options={"input_cells": 5, "envelope_points": 200},
        ),
        "lotka_volterra_2d_euler": Budget(
            n_data=2_000,
            cells=20,
            n_test=20_000,
            options={"input_cells": 5, "envelope_points": 200},
        ),
        "lorenz_tac": Budget(
            n_data=500_000, cells=24, n_test=20_000, options={"input_cells": 8, "margin": 0.05}
        ),
        # 10 input cells as in [saoud2026complete], Sec. VI-B
        "vehicle_ct_saoud": Budget(
            n_data=10_000, cells=20, n_test=20_000, options={"input_cells": 10}
        ),
        # coarse grids: the model-based reference finds no winning state here (seconds);
        # the full preset's grids solve the sources' problem
        **{
            bid: Budget(
                n_data=2_000,
                cells=20,
                n_test=5_000,
                options={
                    "cells_per_axis": [26, 26, 17],
                    "grid": "centred",
                    "input_axes": [_MAZE_INPUTS, _MAZE_INPUTS],
                },
            )
            for bid in ("vehicle_reach_ajeleye", "vehicle_reach_kazemi")
        },
        # small course (made by ddma): a coarse grid on which no method wins (seconds); the
        # slow growth-bound method (Ajeleye et al.) is skipped by its pair limit
        "vehicle_reach_course": Budget(
            n_data=2_000,
            cells=9,
            n_test=5_000,
            options={
                "cells_per_axis": [9, 9, 7],
                "grid": "centred",
                "input_axes": [_COURSE_INPUTS, _COURSE_INPUTS],
            },
        ),
    },
    "full": {
        "scalar_map_tac": Budget(
            n_data=1_000_000, cells=51, n_test=50_000, options={"margin": 0.01}
        ),
        "scalar_map_thesis": Budget(
            n_data=1_000_000, cells=51, n_test=50_000, options={"margin": 0.01}
        ),
        "acc2d_l4dc": Budget(n_data=20_000, cells=60, n_test=200_000),
        "lotka_volterra_2d": Budget(
            n_data=50_000,
            cells=60,
            n_test=200_000,
            options={"input_cells": 9, "envelope_points": 2_000},
        ),
        "lotka_volterra_2d_euler": Budget(
            n_data=50_000,
            cells=60,
            n_test=200_000,
            options={"input_cells": 9, "envelope_points": 2_000},
        ),
        "lorenz_tac": Budget(
            n_data=10_000_000,
            cells=51,
            n_test=200_000,
            options={
                "input_cells": 51,
                "margin": 0.05,
                "n_lp_pairs": 50_000,
                "n_w_pairs": 1_000_000,
            },
        ),
        # grid of 0.13 x 0.13 x 0.18 with cell centres on the bounds of X (as the grid of
        # Reissig et al. 2017, Sec. IX-A, refined); the sources' inputs {0, +-0.3, +-0.6,
        # +-0.9}^2 (input grid 0.3 in all three sources)
        **{
            bid: Budget(
                n_data=20_000,
                cells=40,
                n_test=50_000,
                options={
                    "cells_per_axis": [76, 76, 41],
                    "grid": "centred",
                    "input_axes": [_MAZE_INPUTS, _MAZE_INPUTS],
                    "max_pairs": None,
                    "workers": "auto",
                },
            )
            for bid in ("vehicle_reach_ajeleye", "vehicle_reach_kazemi")
        },
        # the head-to-head grid of the small course: the reference wins the start here
        # (25 x 25 x 21 centred cells, 25 inputs; about 330,000 pairs)
        "vehicle_reach_course": Budget(
            n_data=20_000,
            cells=25,
            n_test=20_000,
            options={
                "cells_per_axis": [25, 25, 21],
                "grid": "centred",
                "input_axes": [_COURSE_INPUTS, _COURSE_INPUTS],
                "max_pairs": None,
                "workers": "auto",
            },
        ),
    },
}


def default_budget(benchmark_id: str, preset: str = "quick") -> Budget:
    """The budget of ``benchmark_id`` in ``preset`` (``"quick"`` or ``"full"``)."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    return PRESETS[preset].get(benchmark_id, Budget())


# ----------------------------------------------------------------------------- results

#: Default grouping of :meth:`Results.dominances`: information track and guarantee kind
#: (names of :data:`ddma.comparison.GROUPINGS`).
DEFAULT_GROUPING = ("track", "guarantee")


@dataclass(frozen=True)
class Results:
    """The runs of :func:`compare`, with tables and export."""

    runs: tuple[Run, ...]

    def ok(self, task: str | None = None) -> list[Run]:
        """Successful runs (of one task)."""
        return [r for r in self.runs if r.status == "ok" and (task is None or r.task == task)]

    def filter(self, **kw) -> Results:
        """Runs whose attributes equal the given values, e.g. ``filter(benchmark="lorenz_tac")``."""
        return Results(
            tuple(r for r in self.runs if all(getattr(r, k) == v for k, v in kw.items()))
        )

    def as_dicts(self) -> list[dict[str, Any]]:
        """Every run as a plain dictionary."""
        return [r.as_dict() for r in self.runs]

    def to_json(self, path=None, **meta) -> str:
        """JSON of every run and of the dominance relations (:meth:`dominances`), written
        to ``path`` if given; ``meta`` adds top-level fields."""
        import json

        doms = [d.as_dict() for d in self.dominances()]
        text = json.dumps({**meta, "runs": self.as_dicts(), "dominance": doms}, indent=2)
        if path is not None:
            from pathlib import Path

            Path(path).write_text(text)
        return text

    def table(self, task: str, benchmark: str, columns: Sequence[str] | None = None):
        """``(header, rows)`` of the successful runs of ``task`` on ``benchmark``.

        Default columns: the method, every metric any of these runs reported (registered
        metrics first, in table order), and the guarantee. One row per method: when a
        method has several runs (several seeds, see :func:`compare`), a numeric cell is a
        :class:`Spread` (median, min, max over the runs that report it), and the guarantee
        says in how many runs it was vacuous or refuted.
        """
        runs = [r for r in self.ok(task) if r.benchmark == benchmark]
        if columns is None:
            seen = {k for r in runs for k in r.metrics}
            columns = [m for m in _METRICS if m in seen] + sorted(seen - set(_METRICS))
        header = ["method", *columns, "guarantee"]
        groups: dict[str, list[Run]] = {}
        for r in runs:
            groups.setdefault(r.method, []).append(r)
        n_all: dict[str, int] = {}
        for r in self.runs:
            if r.task == task and r.benchmark == benchmark:
                n_all[r.method] = n_all.get(r.method, 0) + 1
        rows = []
        for name, rs in groups.items():
            n = n_all.get(name, len(rs))
            shown = name + (f" ({rs[0].access})" if rs[0].access != "data" else "")
            if n == 1:
                r = rs[0]
                rows.append([shown, *[r.metrics.get(c) for c in columns], r.guarantee_label()])
                continue
            labels = list(dict.fromkeys(r.guarantee_label().split("; ")[0] for r in rs))
            label = labels[0] if len(labels) == 1 else " | ".join(labels) + " (differs by run)"
            if len(rs) < n:
                label += f"; ok in {len(rs)}/{n} runs"
            for what in ("vacuous", "refuted"):
                k = sum(1 for r in rs if getattr(r, what))
                if k:
                    label += f"; {what} in {k}/{len(rs)} runs"
            rows.append([shown, *[_cell([r.metrics.get(c) for r in rs]) for c in columns], label])
        return header, rows

    def dominance(self, task: str, benchmark: str, *, group_by: Sequence = DEFAULT_GROUPING, **kw):
        """The Pareto dominance relation of the methods of ``task`` on ``benchmark``
        (:func:`ddma.comparison.dominance`; keywords ``criteria``, ``kinds``, ``include``,
        ``group`` are passed on). Raises ``ValueError`` if the ok runs fall in several
        groups of ``group_by`` (see :meth:`dominances`): pass ``include=`` to pick one,
        ``group_by=()`` to rank them together, or call :meth:`dominances`."""
        from ._criteria import dominance, group_key

        if group_by and kw.get("include") is None:
            key = group_key(group_by)
            labels = {key(r) for r in self.ok(task) if r.benchmark == benchmark}
            if len(labels) > 1:
                raise ValueError(
                    f"the runs fall in several groups {sorted(labels)}; pass include=, "
                    "group_by=() or use dominances()"
                )
        return dominance(self.runs, task, benchmark, **kw)

    def dominances(self, *, group_by: Sequence = DEFAULT_GROUPING, **kw) -> list:
        """One :class:`~ddma.comparison.Dominance` per (task, benchmark) pair with ok runs
        and per group of ok runs: ``group_by`` names groupings of
        :data:`ddma.comparison.GROUPINGS` (``"track"``, ``"guarantee"``, or one added
        with :func:`~ddma.comparison.register_grouping`) and/or functions of a run;
        methods are ranked only within their group. A pair whose ok runs all fall in one
        group is not split. ``group_by=()`` ranks all methods together. By default
        (:data:`DEFAULT_GROUPING`) methods that see the true system are ranked apart from
        data-driven ones, and deterministic, probabilistic and conditional claims apart
        from each other."""
        from ._criteria import dominance, group_key

        key = group_key(group_by)
        out = []
        pairs = list(dict.fromkeys((r.task, r.benchmark) for r in self.ok()))
        for t, b in pairs:
            ok = [r for r in self.ok(t) if r.benchmark == b]
            labels = list(dict.fromkeys(key(r) for r in ok)) if group_by else []
            if len(labels) <= 1:
                out.append(dominance(self.runs, t, b, **kw))
                continue
            for i, lab in enumerate(labels):
                # methods with no ok run belong to no group: list them with the first
                out.append(
                    dominance(
                        self.runs,
                        t,
                        b,
                        include=lambda r, lab=lab: key(r) == lab,
                        group=lab,
                        keep_failed=i == 0,
                        **kw,
                    )
                )
        return out

    def dominance_counts(self, **kw) -> str:
        """Markdown count, over all benchmarks, of how often each ranked method dominates
        another and is dominated, and how often it is on the Pareto front (raw values of
        different benchmarks are never averaged)."""
        stats: dict[str, list[int]] = {}
        for d in self.dominances(**kw):
            for m in d.methods:
                s = stats.setdefault(m, [0, 0, 0, 0])
                s[0] += 1
                s[1] += m in d.front
                s[2] += sum(1 for o in d.methods if o != m and d.verdict(m, o) == "dominates")
                s[3] += len(d.dominated_by(m))
        out = [
            "| method | ranked on | on the front | dominates | dominated by |",
            "|---|---|---|---|---|",
        ]
        for m, (n, f, w, lost) in stats.items():
            out.append(f"| {m} | {n} | {f} | {w} | {lost} |")
        return "\n".join(out) + "\n"

    def to_markdown(
        self,
        task: str | None = None,
        benchmark: str | None = None,
        columns: Sequence[str] | None = None,
        show_skipped: bool = False,
        scores: bool = True,
        dominance: bool = False,
    ) -> str:
        """Markdown tables, one per (task, benchmark) pair with successful runs, each
        followed (with ``scores``) by the score table of its methods over the ranked
        criteria (:meth:`Dominance.score_table`: values, gap to the best, soundness, the
        Pareto front marked) and (with ``dominance``) by the dominance matrix, then the
        failed runs (and, with ``show_skipped``, the runs that did not apply, with
        why)."""
        pairs = []
        for r in self.ok(task):
            key = (r.task, r.benchmark)
            if (benchmark is None or r.benchmark == benchmark) and key not in pairs:
                pairs.append(key)
        out = []
        doms: dict[tuple[str, str], list] = {}
        if dominance or scores:
            for d in self.dominances():
                doms.setdefault((d.task, d.benchmark), []).append(d)
        for t, b in pairs:
            header, rows = self.table(t, b, columns)
            out.append(f"**{t}** on `{b}`\n")
            out.append("| " + " | ".join(_label(h) for h in header) + " |")
            out.append("|" + "---|" * len(header))
            for row in rows:
                out.append("| " + " | ".join(_fmt(v) for v in row) + " |")
            out.append("")
            if scores:
                from ._criteria import score_table

                out.append(score_table(doms.get((t, b), [])))
            if dominance:
                for d in doms.get((t, b), []):
                    out.append(d.to_markdown())
        statuses = ("error", "not_applicable") if show_skipped else ("error",)
        other = [
            r
            for r in self.runs
            if r.status in statuses
            and (task is None or r.task == task)
            and (benchmark is None or r.benchmark == benchmark)
        ]
        if other:
            out.append("| method | benchmark | status | reason |")
            out.append("|---|---|---|---|")
            for r in other:
                reason = r.message.splitlines()[0] if r.message else ""
                out.append(f"| {r.method} | `{r.benchmark}` | {r.status} | {reason} |")
            out.append("")
        return "\n".join(out)

    def coverage(self) -> str:
        """Markdown matrix of methods (rows) by benchmarks (columns): ``ok``, ``error`` or
        ``-`` (does not apply); with several runs per cell (seeds) and mixed outcomes,
        each status with its count, e.g. ``ok 4/5, error 1/5``."""
        bms = list(dict.fromkeys(r.benchmark for r in self.runs))
        ms = list(dict.fromkeys(r.method for r in self.runs))
        statuses: dict[tuple[str, str], list[str]] = {}
        for r in self.runs:
            statuses.setdefault((r.method, r.benchmark), []).append(r.status)
        sym = {"ok": "ok", "error": "error", "not_applicable": "-"}

        def mark(st):
            if not st:
                return ""
            if len(set(st)) == 1:
                return sym.get(st[0], st[0])
            return ", ".join(f"{sym.get(x, x)} {st.count(x)}/{len(st)}" for x in dict.fromkeys(st))

        out = ["| method | task | " + " | ".join(f"`{b}`" for b in bms) + " |"]
        out.append("|---|---|" + "---|" * len(bms))
        task = {r.method: r.task for r in self.runs}
        for m in ms:
            row = [mark(statuses.get((m, b), [])) for b in bms]
            out.append(f"| {m} | {task[m]} | " + " | ".join(row) + " |")
        return "\n".join(out) + "\n"


def _cell(values):
    """One table cell for the values of a metric over several runs: a :class:`Spread` for
    numbers, the common value when all runs agree, else ``"varies"``."""
    sp = Spread.of(values)
    if sp is not None:
        return sp
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return vals[0] if all(v == vals[0] for v in vals) else "varies"


@dataclass(frozen=True)
class Spread:
    """Median, minimum and maximum of one metric over several runs (seeds), and how many
    runs gave a finite value. Shown as ``median [min, max]``, followed by ``(n = k)``
    when only ``k`` of the runs gave one (missing, NaN or infinite values are left out)."""

    median: float
    min: float
    max: float
    n: int
    of_runs: int = 0

    @classmethod
    def of(cls, values):
        """The spread of the numeric values (``None`` and booleans ignored); ``None`` if
        there is none."""
        nums = [
            x
            for x in values
            if isinstance(x, (int, float, np.integer, np.floating))
            and not isinstance(x, (bool, np.bool_))
        ]
        v = [float(x) for x in nums if math.isfinite(float(x))]
        if not v:
            return None
        med = float(np.median(v))
        if all(isinstance(x, (int, np.integer)) for x in nums):
            # counts stay counts in the table (a median of an even number may be .5)
            med = int(med) if med.is_integer() else med
            return cls(med, int(min(v)), int(max(v)), len(v), len(values))
        return cls(med, min(v), max(v), len(v), len(values))

    def __str__(self) -> str:
        s = _fmt(self.median)
        if self.min != self.max:
            s += f" [{_fmt(self.min)}, {_fmt(self.max)}]"
        if self.of_runs and self.n < self.of_runs:
            s += f" (n = {self.n})"
        return s


def _label(name: str) -> str:
    m = _METRICS.get(name)
    return f"{name} [{m.unit}]" if m is not None and m.unit else name


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, Spread):
        return str(v)
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not math.isfinite(v):
            return str(v)
        if v == 0:
            return "0"
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
    return str(v)


__all__ = [
    "CRITERION_KINDS",
    "Criterion",
    "Family",
    "criteria",
    "families",
    "register_criterion",
    "register_family",
    "retire_criterion",
    "Budget",
    "Citation",
    "Context",
    "GuaranteeSummary",
    "Method",
    "Metric",
    "Outcome",
    "PRESETS",
    "Results",
    "Run",
    "Spread",
    "Task",
    "compare",
    "default_budget",
    "get_method",
    "methods",
    "metrics",
    "register",
    "register_metric",
    "register_task",
    "run_method",
    "tasks",
    "unregister",
]
