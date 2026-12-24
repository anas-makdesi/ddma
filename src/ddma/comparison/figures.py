"""Publication figures of comparison results (requires matplotlib).

Every figure is drawn from what a method returned, through its capabilities only
(``contains`` for a set), so it works for any set shape and from stored runs
(:class:`~ddma.comparison.ResultStore`) without a rerun:

* :func:`plot_sets` - the certified set of each method (winning set of a reach-avoid
  problem, controlled invariant safe set, ...) over two state coordinates, one panel per
  method on shared axes, with the specification's sets drawn on top. Hidden coordinates
  are projected: the shade is the fraction of the hidden coordinates' samples that lie in
  the set (1 = every heading is won, for example), so a 3-D winning set reads in 2-D.
* :func:`plot_scores` - the scores of each method per criterion, one small panel per
  criterion (no shared value axis between criteria), methods in a fixed order and colour.
* :func:`style` - the shared style (sizes for single- and double-column papers, fonts,
  thin axes); :func:`method_color` - the fixed colour of each method in every figure.

Save with ``fig.savefig("name.pdf")`` (vector) or ``.png`` (``dpi=300`` by default).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "COLUMN_WIDTH",
    "PAGE_WIDTH",
    "PALETTE",
    "method_color",
    "method_label",
    "plot_scores",
    "plot_sets",
    "projected_fraction",
    "style",
]

#: Width in inches of one column and of a full page (IEEE two-column layout).
COLUMN_WIDTH = 3.5
PAGE_WIDTH = 7.16

#: Categorical colours in a fixed order (a validated colour-blind-safe order, adjacent
#: pairs; light background). A method keeps its colour in every figure
#: (:func:`method_color`).
PALETTE = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)

#: Single-hue sequential ramp (light to dark blue) for the share of a set.
_SEQUENTIAL = ("#ffffff", "#d6e6f9", "#9cc3f0", "#5c9de6", "#257de0", "#1659a6", "#0d3a6e")

_INK = "#191919"
_INK_2 = "#666666"
_AVOID = "#8a8a8a"
_GRID = "#e6e6e6"

_COLORS: dict[str, str] = {}


def method_color(name: str) -> str:
    """The fixed colour of method ``name``: the first free slot of :data:`PALETTE` when
    the method is first drawn in this session, kept afterwards (colour follows the
    method, never its rank). Beyond eight methods colours repeat; use panels or labels."""
    if name not in _COLORS:
        _COLORS[name] = PALETTE[len(_COLORS) % len(PALETTE)]
    return _COLORS[name]


#: Short labels of methods in figures (open: add entries for new methods).
LABELS: dict[str, str] = {
    "ddma.symbolic.flow_bound": "Reference (model)",
    "ddma.symbolic.bounded_derivatives.reach": "Bounded derivatives, known",
    "ddma.symbolic.bounded_derivatives.estimated.reach": "Bounded derivatives, estimated",
    "ddma.pac_abstraction.reach": "Devonport et al. (most states)",
    "ddma.random_exploration.reach": "Coppola et al. (most starts)",
    "ddma.symbolic.scenario_growth.reach": "Kazemi et al. (corrected)",
    "ddma.symbolic.growth_bound.reach": "Ajeleye et al. (corrected)",
    "ddma.symbolic.growth_bound.reach.optimised_grid": "Ajeleye et al. (corrected, grid (16))",
    "ddma.symbolic.bounded_derivatives": "Bounded derivatives, known",
    "ddma.symbolic.bounded_derivatives.estimated": "Bounded derivatives, estimated",
    "ddma.symbolic.growth_bound": "Ajeleye et al. (corrected)",
    "ddma.symbolic.growth_bound.paper_bias": "Ajeleye et al. (printed)",
    "ddma.symbolic.monotone": "Monotone abstraction",
    "ddma.conformance.lti.safety": "Conformant linear model",
    "ddma.monotone_envelope": "Monotone envelope",
    "ddma.embedding_envelope": "Embedding envelope",
}


def method_label(name: str) -> str:
    """Label of a method in figures (:data:`LABELS`, else its name without ``ddma.``)."""
    return LABELS.get(name, name.removeprefix("ddma."))


@contextlib.contextmanager
def style(font_size: float = 8.0):
    """Context in which figures get the shared look: small serif-free fonts sized for a
    printed column, thin dark axes on the left and bottom only, light grid, 300 dpi."""
    import matplotlib as mpl

    rc = {
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": _INK_2,
        "axes.labelcolor": _INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": _INK_2,
        "ytick.color": _INK_2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "text.color": _INK,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
    }
    with mpl.rc_context(rc):
        yield


# ----------------------------------------------------------------------------- inputs


def _entries(sets) -> list[tuple[str, Any, dict[str, Any]]]:
    """(method name, set object, info) from stored runs, a mapping name -> set, or a
    sequence of (name, set) pairs."""
    from ._store import StoredRun

    out = []
    if isinstance(sets, Mapping):
        sets = list(sets.items())
    for item in sets:
        if isinstance(item, StoredRun):
            run = item.run()
            out.append((item.method, item.set(), {"run": run, "benchmark": item.benchmark}))
        else:
            name, s = item
            out.append((name, s, {}))
    return out


def _bounds(benchmark, region, results) -> tuple[np.ndarray, np.ndarray]:
    if region is not None:
        lo, hi = (np.asarray(a, float) for a in region)
        return lo, hi
    lo = hi = None
    if benchmark is not None:
        for key in ("X_eval", "X", "X_data"):
            S = benchmark.sets.get(key)
            if S is not None and hasattr(S, "lo"):
                lo, hi = np.asarray(S.lo, float), np.asarray(S.hi, float)
                break
    if lo is not None and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
        return lo, hi
    for r in results:  # a stored grid knows its extent
        edges = getattr(r, "edges", None)
        if edges is not None:
            glo = np.array([e[0] for e in edges])
            ghi = np.array([e[-1] for e in edges])
            if lo is None:
                return glo, ghi
            return np.where(np.isfinite(lo), lo, glo), np.where(np.isfinite(hi), hi, ghi)
    raise ValueError("give region=(lo, hi): the state set is unbounded and no grid is known")


def projected_fraction(contains, lo, hi, axes=(0, 1), resolution=300, hidden=16):
    """Share of the set over two coordinates.

    ``contains(x)`` is tested on a ``resolution`` x ``resolution`` grid of the box
    ``[lo, hi]`` in the coordinates ``axes``, each point combined with ``hidden`` evenly
    spaced values (cell midpoints) of every other coordinate. Returns ``(xs, ys, F)``,
    the grid centres and the fraction ``F[j, i]`` of hidden samples in the set at
    ``(xs[i], ys[j])``: 1 where every sample is in the set, 0 where none is (a sample
    estimate of the hidden coordinates' share; exact for 2-D sets up to the grid)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = lo.size
    a, b = axes
    res = (resolution, resolution) if np.isscalar(resolution) else tuple(resolution)
    xs = lo[a] + (np.arange(res[0]) + 0.5) * (hi[a] - lo[a]) / res[0]
    ys = lo[b] + (np.arange(res[1]) + 0.5) * (hi[b] - lo[b]) / res[1]
    others = [i for i in range(n) if i not in (a, b)]
    k = max(1, int(hidden))
    hidden_vals = [lo[i] + (np.arange(k) + 0.5) * (hi[i] - lo[i]) / k for i in others]
    combos = (
        np.stack(np.meshgrid(*hidden_vals, indexing="ij"), -1).reshape(-1, len(others))
        if others
        else np.zeros((1, 0))
    )
    GX, GY = np.meshgrid(xs, ys)
    plane = np.stack([GX.ravel(), GY.ravel()], 1)
    count = np.zeros(plane.shape[0])
    pts = np.empty((plane.shape[0], n))
    pts[:, a], pts[:, b] = plane[:, 0], plane[:, 1]
    for h in combos:
        if others:
            pts[:, others] = h
        count += np.asarray(contains(pts), bool)
    return xs, ys, (count / len(combos)).reshape(GY.shape)


def _boxes(S):
    """Boxes (lo, hi) of a box or union of boxes, else None."""
    if S is None:
        return []
    members = getattr(S, "members", None)
    if members is not None:
        out = []
        for m in members:
            b = _boxes(m)
            if b is None:
                return None
            out.extend(b)
        return out
    if hasattr(S, "lo") and hasattr(S, "hi"):
        return [(np.asarray(S.lo, float), np.asarray(S.hi, float))]
    return None


def _draw_region(ax, S, axes, lo, hi, *, kind):
    """Draw a specification set: boxes as rectangles, other sets by their contains on a
    grid (outline). ``kind``: "avoid" (grey fill), "target" (outlined, hatched), "safe"
    (dashed outline), "start" (marker)."""
    from matplotlib.patches import Rectangle

    a, b = axes
    if kind == "start":
        pts = getattr(S, "points", None)
        if pts is not None:
            P = np.atleast_2d(np.asarray(pts, float))
            ax.plot(P[:, a], P[:, b], "o", ms=4, mfc="white", mec=_INK, mew=1.0, zorder=6)
        return
    boxes = _boxes(S)
    if boxes is None:  # any other set: its outline from contains (middle of hidden axes)
        xs, ys, F = projected_fraction(S.contains, lo, hi, axes, resolution=200, hidden=1)
        ax.contour(xs, ys, F, levels=[0.5], colors=_INK, linewidths=0.8, zorder=5)
        return
    for blo, bhi in boxes:
        x0, x1 = np.clip([blo[a], bhi[a]], lo[a], hi[a])
        y0, y1 = np.clip([blo[b], bhi[b]], lo[b], hi[b])
        if kind == "avoid":
            r = Rectangle((x0, y0), x1 - x0, y1 - y0, fc=_AVOID, ec="none", zorder=4)
        elif kind == "target":
            r = Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fc="none", ec=_INK, lw=0.9, hatch="////", zorder=5
            )
        else:  # safe
            r = Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=_INK, lw=0.8, ls="--", zorder=5)
        ax.add_patch(r)


def plot_sets(
    sets,
    benchmark=None,
    *,
    axes: Sequence[int] = (0, 1),
    region=None,
    resolution: int = 300,
    hidden: int = 16,
    ncols: int | None = None,
    width: float = PAGE_WIDTH,
    labels: Mapping[str, str] | None = None,
    state_labels: Sequence[str] | None = None,
    show_fraction: bool = True,
    title: str | None = None,
):
    """One panel per method: its certified set over the state coordinates ``axes``.

    ``sets``: stored runs (:meth:`ResultStore.entries`), a mapping method name -> set, or
    (name, set) pairs; a set needs ``contains(x)``. ``benchmark``: the entry (or its ID;
    taken from the stored runs if omitted) whose specification is drawn: avoid set in
    grey, target hatched, safe set dashed, initial states as circles. ``region``:
    ``(lo, hi)`` of the plotted box (default: the entry's evaluation region or X; a
    stored grid fills unbounded sides). Other coordinates are projected
    (:func:`projected_fraction` with ``hidden`` samples each): the shade is the share of
    them in the set. Panel titles give the method and, with ``show_fraction``, the run's
    ``winning_fraction`` or ``safe_set_fraction`` (the tables' value), else the share of
    the plotted region in the set. Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap

    from .. import benchmarks as _bm

    items = _entries(sets)
    if not items:
        raise ValueError("no sets to plot")
    if benchmark is None:
        ids = {info.get("benchmark") for _, _, info in items} - {None}
        if len(ids) == 1:
            benchmark = ids.pop()
    if isinstance(benchmark, str):
        benchmark = _bm.get(benchmark)
    lo, hi = _bounds(benchmark, region, [s for _, s, _ in items if s is not None])
    a, b = axes
    n = len(items)
    ncols = ncols or (2 if n == 4 else min(n, 3))
    nrows = math.ceil(n / ncols)
    aspect = (hi[b] - lo[b]) / (hi[a] - lo[a])
    # equal scales only when the two coordinates have comparable ranges; else a panel
    # of 4:3 so that neither coordinate is squashed
    equal = 0.5 <= aspect <= 2.0
    panel_w = width / ncols
    # the colour bar takes about 0.6 in of the width
    plot_w = panel_w - (0.6 / ncols if n > 0 else 0) - 0.15
    panel_h = (plot_w * aspect if equal else 0.75 * plot_w) + 0.5
    cmap = LinearSegmentedColormap.from_list("ddma_share", _SEQUENTIAL)
    flat = ListedColormap([PALETTE[0]])  # 2-D sets: in or out, one colour
    if state_labels is None and benchmark is not None:
        state_labels = getattr(benchmark.system, "state_names", None)
    names = list(state_labels) if state_labels else [f"x{i + 1}" for i in range(lo.size)]
    hidden_axes = [names[i] for i in range(lo.size) if i not in (a, b)]

    with style():
        fig, axs = plt.subplots(
            nrows,
            ncols,
            figsize=(width, panel_h * nrows + 0.5),
            squeeze=False,
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        im = None
        for k, (name, s, _info) in enumerate(items):
            ax = axs[k // ncols][k % ncols]
            ax.set_xlim(lo[a], hi[a])
            ax.set_ylim(lo[b], hi[b])
            ax.set_aspect("equal" if equal else "auto")
            label = (labels or {}).get(name, method_label(name))
            if s is None:
                ax.text(
                    0.5, 0.5, "set not stored", ha="center", va="center",
                    transform=ax.transAxes, color=_INK_2,
                )  # fmt: skip
                ax.set_title(label, loc="left")
                continue
            xs, ys, F = projected_fraction(s.contains, lo, hi, axes, resolution, hidden)
            Fm = np.ma.masked_where(F <= 0, F)
            if F.max() <= 0:
                ax.text(
                    0.5, 0.5, "empty set", ha="center", va="center",
                    transform=ax.transAxes, color=_INK_2,
                )  # fmt: skip
            dx, dy = xs[1] - xs[0], ys[1] - ys[0]
            im = ax.imshow(
                Fm,
                origin="lower",
                extent=(xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2),
                cmap=cmap if hidden_axes else flat,
                vmin=0,
                vmax=1,
                interpolation="nearest",
                aspect=ax.get_aspect(),
                zorder=2,
            )
            if benchmark is not None:
                spec_sets = dict(benchmark.spec.sets)
                for key, kind in (("avoid", "avoid"), ("target", "target"), ("safe", "safe")):
                    if key in spec_sets:
                        _draw_region(ax, spec_sets[key], axes, lo, hi, kind=kind)
                if "X0" in benchmark.sets:
                    _draw_region(ax, benchmark.sets["X0"], axes, lo, hi, kind="start")
            if show_fraction:
                run = _info.get("run")
                shown = None
                for key, what in (
                    ("winning_fraction", "winning"),
                    ("safe_set_fraction", "certified safe"),
                ):
                    v = None if run is None else run.metrics.get(key)
                    if isinstance(v, (int, float)) and math.isfinite(v):
                        shown = f"{what}: {100 * v:.1f} % ({key})"
                        break
                if shown is None:
                    shown = f"{100 * float(F.mean()):.1f} % of the plotted region"
                label = f"{label}\n{shown}"
            ax.set_title(label, loc="left")
        for k in range(n, nrows * ncols):
            axs[k // ncols][k % ncols].set_visible(False)
        for ax in axs[-1]:
            ax.set_xlabel(names[a])
        for row in axs:
            row[0].set_ylabel(names[b])
        if im is not None and hidden_axes:
            cb = fig.colorbar(im, ax=axs, shrink=0.8, aspect=30, pad=0.01)
            cb.set_label(f"share of {', '.join(hidden_axes)} in the set")
            cb.outline.set_linewidth(0.4)
        if title:
            fig.suptitle(title, x=0.0, ha="left", fontweight="bold")
    return fig


def plot_scores(
    results,
    benchmark: str | None = None,
    criteria: Sequence[str] | None = None,
    *,
    task: str | None = None,
    width: float = PAGE_WIDTH,
    labels: Mapping[str, str] | None = None,
    log: Sequence[str] = ("runtime_s",),
):
    """One small panel per criterion: each method's value as a thin horizontal bar,
    methods in the same order and colour in every panel, the best value marked.

    ``results``: :class:`~ddma.comparison.Results` (e.g. ``store.results()``) of one
    benchmark (or name ``benchmark``). ``criteria``: metric names (default: the ranked
    criteria the runs have, and ``runtime_s``). Values over seeds are shown as the
    median with a range line. ``log``: criteria drawn on a log axis. Runs that are not
    ``ok`` are left out; a method refuted or vacuous in some run is drawn hatched, marked
    "refuted" or "vacuous", and never marked best (soundness gate).
    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    from ._core import metrics as _metrics

    runs = [r for r in results.runs if r.status == "ok"]
    if benchmark is not None:
        runs = [r for r in runs if r.benchmark == benchmark]
    if task is not None:
        runs = [r for r in runs if r.task == task]
    if not runs:
        raise ValueError("no ok runs to plot")
    if len({r.benchmark for r in runs}) > 1:
        raise ValueError("runs of several benchmarks: name one with benchmark=")
    reg = _metrics()
    if criteria is None:
        have = set().union(*(r.metrics for r in runs))
        criteria = [k for k, m in reg.items() if m.ranked and k in have]
        if "runtime_s" in have and "runtime_s" not in criteria:
            criteria.append("runtime_s")
    names = list(dict.fromkeys(r.method for r in runs))
    flag = {}
    for r in runs:
        if r.refuted:
            flag[r.method] = "refuted"
        elif r.vacuous and flag.get(r.method) != "refuted":
            flag[r.method] = "vacuous"
    for nm in names:
        method_color(nm)
    ncols = min(len(criteria), 3)
    nrows = math.ceil(len(criteria) / ncols)
    h = 0.22 * len(names) + 0.6
    with style():
        fig, axs = plt.subplots(
            nrows, ncols, figsize=(width, h * nrows), squeeze=False, layout="constrained"
        )
        for k, crit in enumerate(criteria):
            ax = axs[k // ncols][k % ncols]
            m = reg.get(crit)
            vals = []
            for nm in names:
                v = [
                    float(r.metrics[crit])
                    for r in runs
                    if r.method == nm and isinstance(r.metrics.get(crit), (int, float))
                ]
                v = [x for x in v if math.isfinite(x)]
                vals.append((np.median(v), min(v), max(v)) if v else None)
            y = np.arange(len(names))[::-1]
            finite = [v[0] for v in vals if v is not None]
            sound = [v[0] for nm, v in zip(names, vals) if v is not None and nm not in flag]
            better = getattr(m, "better", None)
            best = None
            if sound and better in ("higher", "lower") and len(set(finite)) > 1:
                best = max(sound) if better == "higher" else min(sound)
            for yi, nm, v in zip(y, names, vals):
                if v is None:
                    ax.text(0, yi, " n/a", va="center", color=_INK_2, fontsize=6)
                    continue
                med, vmin, vmax = v
                bad = flag.get(nm)
                ax.barh(
                    yi,
                    med,
                    height=0.55,
                    color="white" if bad else method_color(nm),
                    edgecolor=method_color(nm),
                    hatch="////" if bad else None,
                    lw=0.6 if bad else 0,
                    zorder=2,
                )
                if vmax > vmin:
                    ax.plot([vmin, vmax], [yi, yi], color=_INK, lw=0.8, zorder=3)
                if bad:
                    ax.text(med, yi, f" {bad}", va="center", fontsize=6, color=_INK_2)
                elif best is not None and med == best:
                    ax.text(med, yi, " best", va="center", fontsize=6, color=_INK)
            ax.set_yticks(y)
            if k % ncols == 0:
                ax.set_yticklabels([(labels or {}).get(nm, method_label(nm)) for nm in names])
            else:
                ax.set_yticklabels([])
            unit = getattr(m, "unit", "") if m is not None else ""
            arrow = {"higher": "\nhigher is better", "lower": "\nlower is better"}.get(better, "")
            ax.set_title(crit + (f" [{unit}]" if unit else "") + arrow, loc="left")
            if crit in log and finite and min(finite) > 0:
                ax.set_xscale("log")
            ax.grid(axis="x", color=_GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
        for k in range(len(criteria), nrows * ncols):
            axs[k // ncols][k % ncols].set_visible(False)
        fig.suptitle(f"{runs[0].task} on {runs[0].benchmark}", x=0.0, ha="left", fontweight="bold")
    return fig
