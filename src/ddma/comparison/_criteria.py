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

Common-region criteria (criteria decision doc, D2; :class:`CommonRegionCriterion`): a
criterion averaged over the test points where *every* compared method gives a value, so
that a method is not rewarded for declining the hard part of the domain. In the score
table the region is the one common to all ranked methods of the group; in the dominance
relation it is the one common to each pair (so adding a method changes no other pair's
verdict). When that region is smaller than ``min_fraction`` of the test points (10 %, a
proposal with no source) the criterion is left out (score) or the pair is not compared on
it (dominance). Per seed the average is taken over that seed's test points; over seeds,
the seed rule above applies.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._core import _FAMILIES, _METRICS, COMPLEXITY_SYMBOLS, Complexity, Metric, Run, _fmt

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
class CommonRegionCriterion:
    """A criterion measured on the region common to the compared methods.

    - ``name``: the registered :class:`Metric` it fills (family, order, description).
    - ``pointwise``: the key of :attr:`Run.pointwise` it averages (values per test point,
      NaN where the method gives none).
    - ``min_fraction``: smallest common region, as a fraction of the test points, on
      which the criterion is reported (default 0.1: a proposal, no source).
    """

    name: str
    pointwise: str
    min_fraction: float = 0.1

    def __post_init__(self):
        if not 0.0 <= self.min_fraction <= 1.0:
            raise ValueError(f"{self.name!r}: min_fraction must lie in [0, 1]")


_COMMON: dict[str, CommonRegionCriterion] = {}


def register_common_criterion(criterion: CommonRegionCriterion) -> CommonRegionCriterion:
    """Add (or replace) a common-region criterion; its metric must be registered first."""
    if criterion.name not in _METRICS:
        raise ValueError(f"register the metric {criterion.name!r} first")
    _COMMON[criterion.name] = criterion
    return criterion


def common_criteria() -> dict[str, CommonRegionCriterion]:
    """Registered common-region criteria by name."""
    return dict(_COMMON)


def _test_points(r: Run):
    """What the run's test points depend on (the task draws them from the budget)."""
    b = r.budget
    return None if b is None else (b.seed, b.n_test, b.n_data, b.cells)


def _pointwise_by_run(runs: Sequence[Run], key: str) -> dict | None:
    """Per-point values of each run, keyed by its test points; None when some run lacks
    them or two runs share test points (as for ordinary criteria, a value missing in one
    run means the method does not report the criterion)."""
    out = {}
    for r in runs:
        v = r.pointwise.get(key)
        k = _test_points(r)
        if v is None or k in out:
            return None
        out[k] = np.asarray(v, float).reshape(-1)
    return out or None


def common_region_values(
    criterion: CommonRegionCriterion, runs: Mapping[str, Sequence[Run]]
) -> tuple[dict[str, list[float]], list[float]]:
    """The values of ``criterion`` on the region common to the methods of ``runs``
    (method -> its runs), one per seed, and the fraction of the test points in that
    region per seed.

    Only methods with per-point values in every run take part (the others do not shrink
    the region and get no value). The participants get empty value lists when they do
    not share the same test points in every run (the fractions are then empty too) or
    when the region is below ``min_fraction`` in some seed (all fractions are returned,
    so that ``min(fractions)`` shows it)."""
    per = {m: _pointwise_by_run(rs, criterion.pointwise) for m, rs in runs.items()}
    per = {m: d for m, d in per.items() if d}
    if not per:
        return {}, []
    empty: dict[str, list[float]] = {m: [] for m in per}
    keys = [set(d) for d in per.values()]
    if any(k != keys[0] for k in keys):
        return empty, []
    vals: dict[str, list[float]] = {m: [] for m in per}
    fracs: list[float] = []
    for k in sorted(keys[0], key=str):
        arrs = [per[m][k] for m in per]
        if len({a.shape for a in arrs}) > 1:
            return empty, []
        mask = np.logical_and.reduce([np.isfinite(a) for a in arrs])
        fracs.append(float(mask.mean()) if mask.size else 0.0)
        for m in per:
            if mask.any():
                vals[m].append(float(per[m][k][mask].mean()))
    if min(fracs) < criterion.min_fraction or not all(fracs):
        return empty, fracs
    return vals, fracs


@dataclass(frozen=True)
class PairVerdict:
    """How method ``a`` compares with method ``b`` on one benchmark.

    ``better`` / ``worse`` / ``ties`` / ``incomparable`` name the criteria on which ``a``
    is better, worse, tied or incomparable; ``missing`` the ranked criteria that only one
    of the two reports, or (common-region criteria) on which the two share too small a
    region or no test points. ``verdict`` is one of ``"dominates"``, ``"dominated"``,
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
    - ``scores``: method -> criterion -> value (the median over the seeds, the mean for a
      soft criterion), for the ranked and the excluded methods with ok runs; also for the
      criteria shown but not used for dominance (``reported``). A common-region criterion
      is scored for the ranked methods only, on the region common to all of them.
    - ``reported``: criteria shown in the score table that take no part in the dominance
      relation (:attr:`Metric.use_in_dominance` is False), with ``reported_orders``.
    - ``complexity``: method -> its :class:`Complexity` (as recorded on its runs), for
      the methods that state one.
    - ``common``: common-region criterion -> fraction of the test points in the region
      common to all ranked methods that report it (the smallest over the seeds; ``nan``
      when those methods do not share their test points).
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
    scores: dict[str, dict[str, Any]] = field(default_factory=dict)
    reported: tuple[str, ...] = ()
    reported_orders: tuple[str, ...] = ()
    common: dict[str, float] = field(default_factory=dict)
    complexity: dict[str, Complexity] = field(default_factory=dict)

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
            "reported": list(self.reported),
            "complexity": {m: c.as_list() for m, c in self.complexity.items()},
            "common_region_fraction": dict(self.common),
            "scores": {m: {c: _json(v) for c, v in row.items()} for m, row in self.scores.items()},
            "pairs": [p.as_dict() for p in self.pairs.values()],
        }

    def score_table(self) -> str:
        """Markdown table of the scores (:func:`score_table` of this relation alone)."""
        return score_table([self])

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


def score_table(doms: Sequence[Dominance]) -> str:
    """Markdown table of the scores of the dominance relations of one task and benchmark
    (one per group): one row per method, one column per criterion (grouped by family,
    ``↓`` lower is better, ``↑`` higher is better, ``~`` a soft criterion), each value
    followed by its difference from the best value of a ranked method in that column, in
    % of the best (``best``, ``+24%``, ``-49%``, or ``×12`` for a lower-is-better value
    at least 10 times the best), the group (when there are
    several), a complexity column when some method states its complexity (each step with
    its source, or marked derived; not ranked) and a soundness column (``yes``; ``not
    gated`` for a claim that is not deterministic; else why the method is not ranked). A
    method on the Pareto front of its group is marked ``*``."""
    doms = [d for d in doms if d.scores]
    if not doms:
        return ""
    d0 = doms[0]
    crit: list[str] = []
    orders: dict[str, str] = {}
    for d in doms:
        for c, o in zip((*d.criteria, *d.reported), (*d.orders, *d.reported_orders)):
            if c not in orders:
                crit.append(c)
                orders[c] = o
    fam_rank = {f: i for i, f in enumerate(_FAMILIES)}
    crit.sort(
        key=lambda c: fam_rank.get(_METRICS[c].family, len(fam_rank)) if c in _METRICS else 99
    )
    arrow = {"lower": "↓", "higher": "↑"}
    best = {}
    for c in crit:
        vals = [d.scores[m].get(c) for d in doms for m in d.methods if m in d.scores]
        vals = [v for v in vals if _is_num(v) and np.isfinite(v)]
        if vals and orders[c] in arrow:
            best[c] = min(vals) if orders[c] == "lower" else max(vals)
    several = len(doms) > 1
    title = (
        f"*Scores on `{d0.benchmark}` ({d0.task})*"
        if several
        else (
            f"*Scores on `{d0.benchmark}` ({d0.task}"
            + ("" if d0.group == "all" else f", {d0.group}")
            + ")*"
        )
    )
    head = []
    for c in crit:
        m = _METRICS.get(c)
        fam = f"{m.family}: " if m is not None and m.family else ""
        soft = "~" if m is not None and m.soft else ""
        head.append(f"{fam}{c} {arrow.get(orders[c], '')}{soft}")
    out = [title, ""]
    show_cx = any(m in d.complexity for d in doms for m in d.scores)
    extra = (" | group" if several else "") + (" | cost: complexity" if show_cx else "")
    out.append("| method | " + " | ".join(head) + extra + " | sound |")
    out.append("|---|" + "---|" * (len(head) + 1 + several + show_cx))
    for d in doms:
        # a common-region value is measured on its group's region: compare it within the
        # group only
        local = {}
        for c in crit:
            if c in _COMMON and c in best:
                vs = [d.scores[m].get(c) for m in d.methods if m in d.scores]
                vs = [v for v in vs if _is_num(v) and np.isfinite(v)]
                local[c] = (min(vs) if orders[c] == "lower" else max(vs)) if vs else None
        for m in (*d.methods, *d.excluded):
            if m not in d.scores:
                continue
            cells = [
                _score_cell(d.scores[m].get(c), local.get(c, best.get(c)), orders[c]) for c in crit
            ]
            if m in d.excluded:
                sound = f"not ranked: {d.excluded[m]}"
            elif m in d.unchecked:
                sound = "not gated (claim not deterministic)"
            else:
                sound = "yes"
            star = " *" if m in d.front else ""
            grp = [d.group] if several else []
            # "|" inside a Markdown table cell must be escaped
            c = d.complexity.get(m)
            cx = [("" if c is None else c.short()).replace("|", "\\|")] if show_cx else []
            out.append(f"| {m}{star} | " + " | ".join([*cells, *grp, *cx, sound]) + " |")
    out.append("")
    notes = []
    for d in doms:
        where = f" ({d.group})" if several else ""
        for c, frac in d.common.items():
            cc = _COMMON.get(c)
            head = f"- {c}{where}: averaged over the test points where every ranked method "
            head += "with per-point values gives one"
            if not np.isfinite(frac):
                notes.append(head + "; not scored: the methods do not share their test points.")
                continue
            low = cc is not None and frac < cc.min_fraction
            notes.append(
                head
                + f", {100 * frac:.0f} % of them"
                + (f"; below the {100 * cc.min_fraction:.0f} % minimum, not scored" if low else "")
                + "."
            )
        for c in d.reported:
            notes.append(f"- {c}: shown, not used for the Pareto front.")
    if show_cx:
        notes.append(
            "- complexity: as stated by the source listed below; † derived by ddma (new, "
            "unproven); not ranked. Symbols: " + COMPLEXITY_SYMBOLS + "."
        )
        steps: dict[tuple[str, str], list[str]] = {}
        for d in doms:
            for m in d.scores:
                c = d.complexity.get(m)
                for st in () if c is None else c.steps:
                    who = steps.setdefault((st.describe(), st.note), [])
                    if m not in who:
                        who.append(m)
        for (text, note), who in steps.items():
            notes.append(f"  - {text} ({', '.join(who)})" + (f": {note}" if note else ""))
    if notes:
        out.extend(list(dict.fromkeys(notes)))
        out.append("")
    return "\n".join(out)


def _is_num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _json(v):
    if isinstance(v, float) and not np.isfinite(v):
        return str(v)
    return v if isinstance(v, (int, float, str)) else str(v)


def _pct(x: float) -> str:
    a = abs(x)
    body = f"{a:.0f}" if a >= 10 else f"{a:.1f}" if a >= 1 else f"{a:.2f}"
    return ("+" if x > 0 else "-") + body + "%"


def _score_cell(v, best, order) -> str:
    """The value and its difference from the best value, in % of the best (or a factor
    when it is at least 10 times the best of a lower-is-better criterion)."""
    if v is None:
        return ""
    text = _fmt(v)
    if best is None or not _is_num(v) or not np.isfinite(v):
        return text
    if v == best:
        return text + " (best)"
    if best == 0:
        return text
    if order == "lower" and best > 0 and v / best >= 10:
        return f"{text} (×{v / best:.0f})"
    gap = 100 * (v - best) / abs(best)
    return f"{text} ({_pct(gap)})" if abs(gap) >= 0.005 else text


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
        if c in _COMMON:
            vals, _ = common_region_values(_COMMON[c], {a: a_runs, b: b_runs})
            av, bv = vals.get(a, []), vals.get(b, [])
            if not av and not bv and a in vals and b in vals:
                missing.append(c)  # both report it, but share too small a region
                continue
        else:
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
    keep_failed: bool = False,
) -> Dominance:
    """The dominance relation of the methods of ``task`` on ``benchmark`` among ``runs``.

    ``criteria``: names of criteria to use (default: every ranked criterion, optionally
    only those of the given ``kinds``, see :data:`CRITERION_KINDS`); an explicit list may
    also name criteria that are otherwise only shown (:attr:`Metric.use_in_dominance`
    False).
    ``include``: keep only the ok runs it accepts (a comparison of a subset of methods:
    one track, one guarantee kind, a list of names, ...); the gate still looks at every
    run of a method on the benchmark, and a method with only some of its runs in the
    subset is not ranked. ``group``: label of that subset, shown with the result.
    ``keep_failed``: with ``include``, also list (as not ranked) the methods that have no
    ok run at all, which belong to no subset.

    The gate uses :attr:`Run.refuted`, which tests deterministic claims only; probabilistic
    and conditional claims are not gated yet (a statistical test of the claimed
    confidence is planned), which :attr:`Dominance.unchecked` lists.
    """
    if criteria is None:
        criteria = [
            k for k, m in _METRICS.items() if m.ranked and (kinds is None or m.kind in kinds)
        ]
    else:
        bad = [c for c in criteria if c not in _METRICS or not _METRICS[c].scored]
        if bad:
            raise ValueError(f"not criteria: {bad}")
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
        if include is not None and not here and (ok or not keep_failed):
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

    def present(c: str) -> bool:
        cc = _COMMON.get(c)
        return any(
            c in r.metrics or (cc is not None and cc.pointwise in r.pointwise)
            for rs in ranked.values()
            for r in rs
        )

    fam_rank = {f: i for i, f in enumerate(_FAMILIES)}

    def by_family(cs):
        return tuple(sorted(cs, key=lambda c: fam_rank.get(_METRICS[c].family, len(fam_rank))))

    used = by_family(c for c in criteria if present(c))
    orders = tuple(_METRICS[c].better or "partial order" for c in used)
    reported = by_family(
        k
        for k, m in _METRICS.items()
        if m.scored
        and not m.use_in_dominance
        and (kinds is None or m.kind in kinds)
        and k not in used
        and present(k)
    )
    reported_orders = tuple(_METRICS[c].better or "partial order" for c in reported)
    scores: dict[str, dict[str, Any]] = {}
    for name in (*names, *excluded):
        ok = [r for r in every[name] if r.status == "ok"]
        if include is not None:
            ok = [r for r in ok if include(r)] or ok
        if not ok:
            continue
        row = {}
        for c in (*used, *reported):
            if c in _COMMON:
                continue
            m = _METRICS[c]
            vals = _finite_values(ok, c, m)
            if not vals:
                vals = [r.metrics[c] for r in ok if r.metrics.get(c) is not None]
                if vals and m.order is None:
                    vals = [float(v) for v in vals if np.isfinite(float(v))]
            if not vals:
                continue
            if m.order is not None:
                row[c] = vals[0] if all(v == vals[0] for v in vals) else "varies"
            elif len(vals) == 1:
                raws = [r.metrics.get(c) for r in ok]
                raws = [v for v in raws if _is_num(v) and np.isfinite(v)]
                row[c] = raws[0] if len(raws) == 1 else vals[0]
            else:
                row[c] = float(np.mean(vals) if m.soft else np.median(vals))
        scores[name] = row
    common: dict[str, float] = {}
    for c in (*used, *reported):
        if c not in _COMMON:
            continue
        vals, fracs = common_region_values(_COMMON[c], ranked)
        if vals:
            common[c] = float(min(fracs)) if fracs else float("nan")
        for name, v in vals.items():
            if v:
                scores[name][c] = float(np.mean(v) if _METRICS[c].soft else np.median(v))
    complexity = {
        name: c
        for name in (*names, *excluded)
        for c in [next((r.complexity for r in every[name] if r.complexity), None)]
        if c is not None
    }
    unchecked = tuple(
        n
        for n in names
        if any(r.guarantee is None or r.guarantee.kind != "deterministic" for r in ranked[n])
    )
    return Dominance(
        task,
        benchmark,
        group,
        names,
        used,
        pairs,
        front,
        excluded,
        orders,
        unchecked,
        scores,
        reported,
        reported_orders,
        common,
        complexity,
    )
