"""Pareto dominance between methods on one benchmark (criteria decision doc, D1-D4).

Each ranked criterion (:attr:`Metric.ranked`) orders two methods on one benchmark: better,
worse, tie or incomparable. Method A *dominates* B when A is better on at least one
criterion and no worse on any other criterion that both report; nothing is weighted or
summed (D4). Criteria that only one of the two reports are left out of that pair: a
missing capability is not scored as a loss. Runs that are refuted or vacuous, or failed
in some seed, pass no soundness gate and are listed apart, never ranked (D1).

Pareto dominance over a vector of criteria is standard multi-objective practice; ranking
abstraction methods this way, the seed rule and the tie tolerances are new (not from a
published source), as recorded in the decision doc.

Seed rule (decision doc, Principle 6; a proposal, no source): with several seeds, A is
better than B on a numeric criterion when A's worst seed is better than B's median, worse
when B's worst seed is better than A's median, else a tie. A criterion with a partial
order (:attr:`Metric.order`) is better only when every seed of A is better than every
seed of B (worse likewise), a tie when every pair ties, and incomparable otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._core import _METRICS, Metric, Run

#: Verdicts of one pair (A, B) on all its shared criteria.
DOMINATES, DOMINATED, EQUAL, INCOMPARABLE, NOT_COMPARABLE = (
    "dominates",
    "dominated",
    "equal",
    "incomparable",
    "not comparable",
)

_SYMBOL = {DOMINATES: ">", DOMINATED: "<", EQUAL: "=", INCOMPARABLE: "∥", NOT_COMPARABLE: "?"}


@dataclass(frozen=True)
class PairVerdict:
    """How method ``a`` compares with method ``b`` on one benchmark.

    ``better`` / ``worse`` / ``ties`` / ``incomparable`` name the criteria on which ``a``
    is better, worse, tied or incomparable; ``missing`` the ranked criteria that only one
    of the two reports. ``verdict`` is one of ``"dominates"``, ``"dominated"``,
    ``"equal"`` (tied on every shared criterion), ``"incomparable"`` (better on one,
    worse or incomparable on another) and ``"not comparable"`` (no shared criterion).
    ``soft`` is True when the verdict would differ without the soft criteria (it rests on
    noisy measurements).
    """

    a: str
    b: str
    verdict: str
    better: tuple[str, ...] = ()
    worse: tuple[str, ...] = ()
    ties: tuple[str, ...] = ()
    incomparable: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    soft: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary (JSON-ready)."""
        return {
            "a": self.a,
            "b": self.b,
            "verdict": self.verdict,
            "better": list(self.better),
            "worse": list(self.worse),
            "ties": list(self.ties),
            "incomparable": list(self.incomparable),
            "missing": list(self.missing),
            "soft": self.soft,
        }


@dataclass(frozen=True)
class Dominance:
    """The dominance relation of the ranked methods of one task on one benchmark, within
    one group of runs (``group``: e.g. ``"data track"``; ``"all"`` when not grouped).

    - ``methods``: the ranked methods (those that passed the gate), in run order.
    - ``criteria``: the criteria used.
    - ``pairs``: :class:`PairVerdict` for every ordered pair of distinct ranked methods.
    - ``front``: the ranked methods no other ranked method dominates (Pareto front).
    - ``excluded``: method -> why it was not ranked (refuted, vacuous, failed in a seed).
    - ``orders``: the order of each criterion when computed (``"lower"``, ``"higher"``,
      ``"partial order"``).
    - ``unchecked``: ranked methods whose claim is not deterministic, so the soundness
      gate did not test it (a statistical test is planned).
    """

    task: str
    benchmark: str
    group: str
    methods: tuple[str, ...]
    criteria: tuple[str, ...]
    pairs: dict[tuple[str, str], PairVerdict] = field(default_factory=dict)
    front: tuple[str, ...] = ()
    excluded: dict[str, str] = field(default_factory=dict)
    orders: tuple[str, ...] = ()
    unchecked: tuple[str, ...] = ()

    def verdict(self, a: str, b: str) -> str:
        """The verdict of ``a`` against ``b``."""
        return self.pairs[(a, b)].verdict

    def dominated_by(self, b: str) -> tuple[str, ...]:
        """The ranked methods that dominate ``b``."""
        return tuple(a for a in self.methods if a != b and self.verdict(a, b) == DOMINATES)

    def _cell(self, a: str, b: str) -> str:
        p = self.pairs[(a, b)]
        return _SYMBOL[p.verdict] + ("~" if p.soft else "")

    @property
    def front_hard(self) -> tuple[str, ...]:
        """The Pareto front when the soft criteria are left out."""
        hard = [c for c in self.criteria if not _METRICS.get(c, Metric(c, "")).soft]
        return tuple(
            b
            for b in self.methods
            if not any(
                _hard_verdict(self.pairs[(a, b)], hard) == DOMINATES for a in self.methods if a != b
            )
        )

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary (JSON-ready)."""
        return {
            "task": self.task,
            "benchmark": self.benchmark,
            "group": self.group,
            "methods": list(self.methods),
            "criteria": list(self.criteria),
            "front": list(self.front),
            "front_hard": list(self.front_hard),
            "excluded": dict(self.excluded),
            "unchecked": list(self.unchecked),
            "pairs": [p.as_dict() for p in self.pairs.values()],
        }

    def to_markdown(self) -> str:
        """The Pareto front, the dominance matrix (row against column: ``>`` dominates,
        ``<`` is dominated, ``=`` equal, ``∥`` incomparable, ``?`` no shared criterion;
        ``~`` after a symbol: the verdict rests on soft criteria) and the methods left out
        with why."""
        group = "" if self.group == "all" else f", {self.group}"
        out = [f"*Dominance on `{self.benchmark}` ({self.task}{group})*", ""]
        if self.methods:
            crit = ", ".join(f"{c} ({o})" for c, o in zip(self.criteria, self.orders))
            out.append(f"Criteria: {crit}.")
            out.append("")
            out.append("Pareto front: " + ", ".join(self.front) + ".")
            if self.front_hard != self.front:
                out.append(
                    "Without the soft criteria (noisy timings): " + ", ".join(self.front_hard) + "."
                )
            out.append("")
        if len(self.methods) > 1:
            idx = {m: i + 1 for i, m in enumerate(self.methods)}
            out.append("| | method | " + " | ".join(str(idx[m]) for m in self.methods) + " |")
            out.append("|---|---|" + "---|" * len(self.methods))
            for a in self.methods:
                cells = ["" if a == b else self._cell(a, b) for b in self.methods]
                out.append(f"| {idx[a]} | {a} | " + " | ".join(cells) + " |")
            out.append("")
        for m, why in self.excluded.items():
            out.append(f"- not ranked: {m} ({why})")
        for m in self.unchecked:
            out.append(f"- soundness not gated: {m} (claim not deterministic)")
        if self.excluded or self.unchecked:
            out.append("")
        return "\n".join(out)


def _hard_verdict(p: PairVerdict, hard: Sequence[str]) -> str:
    keep = set(hard)
    return _verdict(
        *[[c for c in x if c in keep] for x in (p.better, p.worse, p.ties, p.incomparable)]
    )


def _gate(runs: Sequence[Run], n_all: int) -> str | None:
    """Why the method's runs may not be ranked, else None."""
    if len(runs) < n_all:
        return f"ok in {len(runs)}/{n_all} runs"
    for what in ("refuted", "vacuous"):
        k = [getattr(r, what) for r in runs if getattr(r, what)]
        if k:
            return f"{what}: {k[0]}" + (f" (in {len(k)}/{len(runs)} runs)" if n_all > 1 else "")
    return None


def _finite_values(runs: Sequence[Run], name: str, metric: Metric) -> list:
    vals = [r.metrics.get(name) for r in runs]
    if any(v is None for v in vals):
        return []
    if metric.order is not None:
        return vals
    out = []
    for v in vals:
        try:
            x = float(v)
        except (TypeError, ValueError):
            return []
        if np.isnan(x):
            return []
        out.append(x)
    return out


def _worst(vals: list[float], metric: Metric) -> float:
    return min(vals) if metric.better == "higher" else max(vals)


def compare_on(metric: Metric, a_vals: Sequence, b_vals: Sequence) -> int | None:
    """One criterion over the seeds of two methods: ``1`` if A is better, ``-1`` if worse,
    ``0`` a tie, ``None`` incomparable (the seed rule of the module docstring)."""
    if metric.order is not None:
        cmp = {metric.compare(a, b) for a in a_vals for b in b_vals}
        if cmp == {1}:
            return 1
        if cmp == {-1}:
            return -1
        if cmp == {0}:
            return 0
        return None
    if metric.soft:  # noisy: compare the means over the seeds
        return metric.compare(float(np.mean(a_vals)), float(np.mean(b_vals)))
    a_med, b_med = float(np.median(a_vals)), float(np.median(b_vals))
    if metric.compare(_worst(list(a_vals), metric), b_med) == 1:
        return 1
    if metric.compare(_worst(list(b_vals), metric), a_med) == 1:
        return -1
    return 0


def pair_verdict(
    a: str, b: str, a_runs: Sequence[Run], b_runs: Sequence[Run], criteria: Iterable[str]
) -> PairVerdict:
    """The :class:`PairVerdict` of method ``a`` (runs ``a_runs``) against ``b``."""
    better, worse, ties, inc, missing = [], [], [], [], []
    for c in criteria:
        m = _METRICS[c]
        av, bv = _finite_values(a_runs, c, m), _finite_values(b_runs, c, m)
        if not av or not bv:
            if av or bv:
                missing.append(c)
            continue
        r = compare_on(m, av, bv)
        {1: better, -1: worse, 0: ties, None: inc}[r].append(c)
    verdict = _verdict(better, worse, ties, inc)
    hard = [[c for c in x if not _METRICS[c].soft] for x in (better, worse, ties, inc)]
    soft = verdict != _verdict(*hard)
    return PairVerdict(
        a, b, verdict, tuple(better), tuple(worse), tuple(ties), tuple(inc), tuple(missing), soft
    )


def _verdict(better, worse, ties, inc) -> str:
    if not (better or worse or ties or inc):
        return NOT_COMPARABLE
    if better and not (worse or inc):
        return DOMINATES
    if worse and not (better or inc):
        return DOMINATED
    if not (better or worse or inc):
        return EQUAL
    return INCOMPARABLE


def _guarantee_kind(r: Run) -> str:
    return "no guarantee" if r.guarantee is None else f"{r.guarantee.kind} guarantee"


#: Named groupings of runs (open: :func:`register_grouping`). Each maps a run to the label
#: of its group; methods are ranked only against methods of the same group.
#: ``"track"``: the information track (data-driven methods apart from those that see the
#: true system); ``"guarantee"``: the kind of the claimed guarantee (deterministic,
#: probabilistic, conditional, none).
GROUPINGS: dict[str, Callable[[Run], str]] = {
    "track": lambda r: f"{r.access} track",
    "guarantee": _guarantee_kind,
}


def register_grouping(name: str, key: Callable[[Run], str]) -> None:
    """Add (or replace) a named grouping: ``key(run)`` is the label of the run's group."""
    GROUPINGS[name] = key


def group_key(group_by: Sequence[str | Callable[[Run], str]]) -> Callable[[Run], str]:
    """One key function from names of :data:`GROUPINGS` and/or functions; labels are
    joined with ``", "``."""
    fs = []
    for g in group_by:
        if callable(g):
            fs.append(g)
        elif g in GROUPINGS:
            fs.append(GROUPINGS[g])
        else:
            raise ValueError(f"unknown grouping {g!r}; known: {sorted(GROUPINGS)}")
    return lambda r: ", ".join(f(r) for f in fs)


def dominance(
    runs: Sequence[Run],
    task: str,
    benchmark: str,
    *,
    criteria: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    include: Callable[[Run], bool] | None = None,
    group: str = "all",
) -> Dominance:
    """The dominance relation of the methods of ``task`` on ``benchmark`` among ``runs``.

    ``criteria``: names of ranked criteria to use (default: every ranked criterion,
    optionally only those of the given ``kinds``, see :data:`CRITERION_KINDS`).
    ``include``: keep only the ok runs it accepts (a comparison of a subset of methods:
    one track, one guarantee kind, a list of names, ...); the gate still looks at every
    run of a method on the benchmark, and a method with only some of its runs in the
    subset is not ranked. ``group``: label of that subset, shown with the result.

    The gate uses :attr:`Run.refuted`, which tests deterministic claims only; probabilistic
    and conditional claims are not gated yet (a statistical test of the claimed
    confidence is planned), which :attr:`Dominance.unchecked` lists.
    """
    if criteria is None:
        criteria = [
            k for k, m in _METRICS.items() if m.ranked and (kinds is None or m.kind in kinds)
        ]
    else:
        bad = [c for c in criteria if c not in _METRICS or not _METRICS[c].ranked]
        if bad:
            raise ValueError(f"not ranked criteria: {bad}")
    pair = [r for r in runs if r.task == task and r.benchmark == benchmark]
    every: dict[str, list[Run]] = {}
    for r in pair:
        every.setdefault(r.method, []).append(r)
    # a method that never applied is not part of the comparison at all
    every = {k: v for k, v in every.items() if any(r.status != "not_applicable" for r in v)}
    # the gate looks at all runs of a method on the pair (all seeds), whatever the subset
    n_all = max((len(v) for v in every.values()), default=0)
    ranked: dict[str, list[Run]] = {}
    excluded: dict[str, str] = {}
    for name, rs in every.items():
        ok = [r for r in rs if r.status == "ok"]
        here = ok if include is None else [r for r in ok if include(r)]
        if include is not None and not here:
            continue  # not part of this subset
        why = _gate(ok, n_all)
        if why is None and len(here) < len(ok):
            why = f"its runs fall in several groups ({len(here)}/{len(ok)} here)"
        if why is None:
            ranked[name] = here
        else:
            excluded[name] = why
    names = tuple(ranked)
    pairs = {
        (a, b): pair_verdict(a, b, ranked[a], ranked[b], criteria)
        for a in names
        for b in names
        if a != b
    }
    front = tuple(
        b for b in names if not any(pairs[(a, b)].verdict == DOMINATES for a in names if a != b)
    )
    used = tuple(c for c in criteria if any(c in r.metrics for rs in ranked.values() for r in rs))
    orders = tuple(_METRICS[c].better or "partial order" for c in used)
    unchecked = tuple(
        n
        for n in names
        if any(r.guarantee is None or r.guarantee.kind != "deterministic" for r in ranked[n])
    )
    return Dominance(task, benchmark, group, names, used, pairs, front, excluded, orders, unchecked)
