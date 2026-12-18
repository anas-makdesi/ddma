"""The ``online_control`` comparison on the unicycle of Makdesi, Girard, Fribourg, ADHS 2024
(``makdesi2024online``, Sec. 5): the online scheme (``ddma.compatible_mpc``) against the same
MPC frozen at the start data (``ddma.compatible_mpc.frozen``).

Both drive the entry ``unicycle_mpc_online`` from the same start with the same disturbance
stream and the same start data; the online scheme learns from its own run. Scores (agreed
with the maintainer on 2026-12-18, "for now"; :mod:`ddma.comparison._online`): unsafe steps,
compute time per step against the period 0.2 s, steps per lap (first and last), and the
one-step prediction error at the visited states with the model at the end of the run. The
size of the certified safe set is not scored, and nothing is ranked against offline methods.

The run goes through the harness's own pieces (method recipe, ``run_online``,
``score_run``) so that it also keeps the trajectories for the figure; the test
``tests/test_online_control.py`` checks that it gives the harness's numbers.

Run:  python reproductions/online_control_compare.py           (paper grid, ten laps, minutes)
      python reproductions/online_control_compare.py --quick   (the CI budget, one lap)
      add --no-plot to skip the figure (reproductions/results/online_control_compare*.png)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save  # noqa: E402

from ddma import benchmarks  # noqa: E402
from ddma.catalogue import get_method  # noqa: E402
from ddma.comparison._core import Context, MethodContext, MethodView, default_budget  # noqa: E402
from ddma.comparison._online import online_scenario, run_online, score_run  # noqa: E402

ENTRY = "unicycle_mpc_online"
METHODS = ("ddma.compatible_mpc", "ddma.compatible_mpc.frozen")
#: metrics whose value depends on the machine (printed on "(timing)" lines)
TIMED = ("time_per_step", "time_per_step_max", "steps_over_period")


def run_one(name, preset):
    """One method through the harness's steps; returns (metrics, run, method metrics)."""
    b = benchmarks.get(ENTRY)
    budget = default_budget(ENTRY, preset)
    ctx = Context(b, budget)
    out = get_method(name).run(MethodView(b), MethodContext(ctx))
    sc = online_scenario(ctx.benchmark)
    opts = budget.options
    run = run_online(
        ctx.benchmark, out.result, sc, ctx.rng("online-disturbance"),
        laps=opts.get("laps"), max_steps=opts.get("max_steps"),
    )  # fmt: skip
    return score_run(run, ctx.benchmark, out.result, sc), run, dict(out.metrics)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def figure(runs, path):
    """Trajectories of both methods on the workspace, and steps per lap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = benchmarks.get(ENTRY)
    sc = online_scenario(b)
    colours = {"red": "red", "yellow": "gold", "green": "green", "blue": "blue"}
    fig, axes = plt.subplots(1, len(runs) + 1, figsize=(5 * (len(runs) + 1), 4.6))
    for ax, (name, (m, run, _)) in zip(axes, runs.items()):
        for g in sc.order:
            G = sc.goals[g]
            ax.add_patch(
                plt.Rectangle((G.lo[0], G.lo[1]), G.hi[0] - G.lo[0], G.hi[1] - G.lo[1],
                              color=colours.get(g, "grey"), alpha=0.5)
            )  # fmt: skip
        for B in getattr(sc.avoid, "members", ()):
            ax.add_patch(
                plt.Rectangle((B.lo[0], B.lo[1]), B.hi[0] - B.lo[0], B.hi[1] - B.lo[1],
                              color="black")
            )  # fmt: skip
        T = run["states"]
        ax.plot(T[:, 0], T[:, 1], color="tab:orange", linewidth=0.6)
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 5)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\n{m['n_steps']} steps, {m['unsafe_steps']} unsafe")
    ax = axes[-1]
    for name, (m, _, _) in runs.items():
        laps = m["steps_per_lap"]
        ax.plot(range(1, len(laps) + 1), laps, marker="o", label=name)
    ax.set_xlabel("lap")
    ax.set_ylabel("steps per lap")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(quick=False, plot=True):
    preset = "quick" if quick else "full"
    runs = {name: run_one(name, preset) for name in METHODS}
    name = "online_control_compare" + ("_quick" if quick else "")
    out = {}
    for meth, (m, _, mm) in runs.items():
        print(f"== {meth}")
        print(f"controller domain cells at the start: {mm['representation_size']}")
        for k, v in m.items():
            if k in TIMED:
                unit = "s" if k.startswith("time_") else ""
                print(f"(timing) {k}: {_fmt(v)} {unit}".rstrip())
            else:
                print(f"{k}: {_fmt(v)}")
        out[meth] = {"scores": m, "method_metrics": mm}
    b = default_budget(ENTRY, preset)
    out["budget"] = {
        "n_data": b.n_data, "seed": b.seed, "options": dict(b.options), "preset": preset,
    }  # fmt: skip
    save(name, out)
    if plot:
        figure(runs, Path(__file__).resolve().parent / "results" / f"{name}.png")
    return out


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main(quick="--quick" in sys.argv, plot="--no-plot" not in sys.argv)
