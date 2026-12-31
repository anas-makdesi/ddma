"""Nazeri, Badings, Soudjani and Abate, "Data-driven yet formal policy synthesis for stochastic
nonlinear dynamical systems", L4DC 2025 (``nazeri2025formal``, read as arXiv:2501.01191v3), with
``ddma.methods.sampled_target_abstraction``.

What is regenerated, for the car, the pendulum and the oscillator of App. E:

- the heatmaps of the probabilities, Figs. 2(a, b), 3(a, b), 4(a, b) and 5 to 8 (15 maps), compared
  cell by cell with the maps read from the colours of the figures (``data/l4dc2025_nazeri.npz``,
  accurate to about 0.01);
- Table 1. The paper does not say from which state the table is; it is the cell whose colours in
  the five figures match the five numbers;
- Figs. 2(c), 3(c) and 4(c), as the share of simulated runs that reach the goal, next to the bound;
- the sizes of the finite models.

Every model comes in two versions. "source" follows the paper's rule that a cell without samples
has the probability 0; its numbers carry no confidence (R-0132, item 4). "ddma" is ddma's default,
with 95 % confidence for the whole model.

Three things are not as printed, because the printed ones do not give the printed results:

1. *Pendulum and oscillator: two time steps per abstract step*, the noise added once. The paper
   takes "15 x 21" and "11 x 11 control samples" for systems with one input. With one time step no
   input at all is enabled at Lambda = 1 (shown below), but Fig. 5 has probabilities up to 1;
2. *Oscillator: standard deviation 0.25*, not covariance 0.25. With the latter the bounds are much
   too low (shown with --full). The oscillator's maps still differ in places;
3. *The factor lambda per coordinate* (``scale="coordinates"``), not with one radius as in Thm. 7.
   With the latter the pendulum's bounds are far too low (shown with --full).

Not given in the paper: the car's time step (1 here) and the noise samples (ours).

Run:  python reproductions/l4dc2025_nazeri.py             (about 1 min)
      python reproductions/l4dc2025_nazeri.py --full      (all maps, 15 min; writes a figure)
"""

import argparse
from pathlib import Path

import numpy as np

from ddma.core import Box, DiscreteTimeSystem, SampledNoise, StochasticSystem, probability_bounds
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.sampled_target_abstraction import reachable_targets, sampled_target_abstraction

PI = np.pi
HERE = Path(__file__).parent


def combine(*axes):
    return np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)


# ------------------------------------------------------------------------------- the systems
def car(x, u, w=None):
    return x + 10 * u[:, :1] * np.stack([np.cos(u[:, 1]), np.sin(u[:, 1])], axis=1)


def pendulum(x, u, w=None):
    return np.stack(
        [x[:, 0] + 0.1 * x[:, 1], x[:, 1] + 0.981 * np.sin(x[:, 0]) + 0.1 * u[:, 0]], axis=1
    )


def oscillator(x, u, w=None):
    v = x[:, 1]
    return np.stack([x[:, 0] + v + 0.5 * u[:, 0], v - 0.0075 * v**3 + u[:, 0]], axis=1)


def twice(f):
    """Two time steps with an input each."""
    return lambda x, u, w=None: f(f(x, u[:, :1]), u[:, 1:])


def cos_range(lo, hi):
    """Smallest and largest cosine on intervals."""
    ends = np.cos([lo, hi])
    top = np.floor(hi / (2 * PI)) >= np.ceil(lo / (2 * PI))
    bottom = np.floor((hi - PI) / (2 * PI)) >= np.ceil((lo - PI) / (2 * PI))
    return np.where(bottom, -1, ends.min(axis=0)), np.where(top, 1, ends.max(axis=0))


def damping_range(lo, hi):
    """Smallest and largest derivative 1 - 0.0225 v^2 on intervals."""
    small = np.where((lo <= 0) & (hi >= 0), 0, np.minimum(np.abs(lo), np.abs(hi)))
    return 1 - 0.0225 * np.maximum(np.abs(lo), np.abs(hi)) ** 2, 1 - 0.0225 * small**2


def matrices(*entries):
    """(cells, 2, 2) from the four entries: largest absolute value of numbers or ranges."""
    rows = [np.abs(e).max(axis=0) if isinstance(e, tuple) else np.asarray(e) for e in entries]
    return np.stack(np.broadcast_arrays(*rows), axis=-1).reshape(-1, 2, 2)


def pendulum_slopes(steps):
    def bound(lo, hi):
        c1 = cos_range(lo[:, 0], hi[:, 0])
        if steps == 1:
            return matrices(1.0, 0.1, tuple(0.981 * c for c in c1), 1.0)
        after = lo[:, 0] + 0.1 * lo[:, 1], hi[:, 0] + 0.1 * hi[:, 1]  # the angle after one step
        c2 = cos_range(*after)
        return matrices(
            tuple(1 + 0.0981 * c for c in c1), 0.2,
            tuple(0.981 * (a + b) for a, b in zip(c1, c2)), tuple(1 + 0.0981 * c for c in c2),
        )  # fmt: skip

    return bound


def oscillator_slopes(steps):
    def bound(lo, hi):
        d1 = damping_range(lo[:, 1], hi[:, 1])
        if steps == 1:
            return matrices(np.ones(len(lo)), 1.0, 0.0, d1)
        # v - 0.0075 v^3 has its extrema at the ends or where the derivative is 0
        turn = np.clip([[-1 / 0.15], [1 / 0.15]], lo[:, 1], hi[:, 1])
        v = np.concatenate([lo[None, :, 1], hi[None, :, 1], turn])
        v = v - 0.0075 * v**3
        d2 = damping_range(v.min(axis=0) - 1, v.max(axis=0) + 1)  # for all inputs
        both = np.array([a * b for a in d1 for b in d2])
        return matrices(
            np.ones(len(lo)), tuple(1 + d for d in d1), 0.0, (both.min(axis=0), both.max(axis=0))
        )

    return bound


def grid(size, cells):
    return RectangularPartition.uniform(np.negative(size), size, cells)


U15, U21, U11 = (np.linspace(-1, 1, k) for k in (15, 21, 11))
CASES = {
    "car": dict(
        f=car, X=grid([10, 10], [40, 40]), size=[0.1, PI], slopes=np.eye(2),
        inputs=combine(np.linspace(-0.1, 0.1, 7), PI * U21), states=7, pieces=7, Lambda=1.5,
        noise=lambda rng, n: rng.uniform(-0.55, 0.55, (n, 2)), merge=0.01,
        goal=Box([5, 5], [7, 7]), unsafe=[Box([-8, -2], [1, 0]), Box([3, -8], [5, 0])],
        printed=(17_770, 452_574), table=(0.016, 0.572, 0.001, 0.490, 0.224),
    ),
    "pendulum": dict(
        f=twice(pendulum), X=grid([PI, 2], [32, 10]), size=[17.5, 17.5], slopes=pendulum_slopes(2),
        inputs=17.5 * combine(U15, U21), states=[15, 21], pieces=15, Lambda=2.0,
        noise=lambda rng, n: rng.uniform([-0.1, -0.2], [0.1, 0.2], (n, 2)), merge=0.005,
        goal=Box([-0.2, -0.4], [0.2, 0.4]), unsafe=[],
        printed=(4_599, 108_193), table=(0.343, 0.761, 0.203, 0.732, 0.0),
    ),
    "oscillator": dict(
        f=twice(oscillator), X=grid([10, 10], [40, 40]), size=[1, 1], slopes=oscillator_slopes(2),
        inputs=combine(U11, U11), states=11, pieces=11, Lambda=3.0,
        noise=lambda rng, n: rng.normal(0, 0.25, (n, 2)), merge=0.01,
        goal=Box([-1, -1], [1, 1]), unsafe=[],
        printed=(25_929, 669_727), table=(0.225, 0.471, 0.149, 0.437, 0.0),
    ),
}  # fmt: skip
#: name of the map, samples, interval, whether Lambda is 1, figures (car, pendulum, oscillator)
MAPS = (
    ("cp1", 1_000, "clopper_pearson", False, ("6(a)", "7(a)", "8(a)")),
    ("cp10", 10_000, "clopper_pearson", False, ("2(a)", "3(a)", "4(a)")),
    ("sc1", 1_000, "scenario", False, ("6(b)", "7(b)", "8(b)")),
    ("sc10", 10_000, "scenario", False, ("2(b)", "3(b)", "4(b)")),
    ("L1", 10_000, "clopper_pearson", True, ("5(a)", "5(b)", "5(c)")),
)


def system(case, n=1, noise=None):
    f, size = case["f"], np.asarray(case["size"], float)
    plane = Box([-np.inf] * 2, [np.inf] * 2)
    samples = (noise or case["noise"])(np.random.default_rng(0), n)
    return StochasticSystem.from_nominal(
        DiscreteTimeSystem(f, plane, Box(-size, size)), SampledNoise(samples)
    )


def factors(case, Lambda=None, **options):
    return reachable_targets(
        system(case), case["X"], case["slopes"], inputs=case["inputs"], states=case["states"],
        pieces=case["pieces"], max_scale=Lambda or case["Lambda"], **options,
    )  # fmt: skip


def masks(case):
    """Goal cells (inside the goal) and unsafe cells (that meet an unsafe box), and the outside."""
    lo, hi = case["X"].cell_boxes(np.arange(case["X"].n_cells))
    tol = 1e-9
    goal = np.all((lo >= case["goal"].lo - tol) & (hi <= case["goal"].hi + tol), axis=1)
    unsafe = np.zeros(len(lo), bool)
    for b in case["unsafe"]:
        unsafe |= np.all((hi > b.lo + tol) & (lo < b.hi - tol), axis=1)
    return np.append(goal, False), np.append(unsafe, True)


def bounds(case, reach, n, interval="clopper_pearson", rule="source", noise=None):
    """The model and its largest guaranteed probabilities to reach the goal at some time."""
    options = {"unseen": "zero"} if rule == "source" else {}
    a = sampled_target_abstraction(
        system(case, n, noise), case["X"], reach=reach, alpha=0.05, interval=interval,
        merge=case["merge"] if n > 1_000 else 0.0, **options,
    )  # fmt: skip
    goal, avoid = masks(case)
    return a, probability_bounds(a, None, target=goal, avoid=avoid)


def simulate(case, reach, result, x0, runs=10_000, steps=1_000):
    """Share of the runs from ``x0`` that reach the goal before anything unsafe."""
    rng = np.random.default_rng(1)
    goal, avoid = masks(case)
    policy = np.asarray(result.controller.policy)
    x, won = np.tile(np.asarray(x0, float), (runs, 1)), 0
    size = np.array(reach.pieces)
    for _ in range(steps):
        x = x[case["X"].contains(x)]
        q = case["X"].index_of(x)
        won += int(goal[q].sum())
        keep = ~goal[q] & ~avoid[q] & (policy[q] >= 0)
        x, q = x[keep], q[keep]
        if not len(x):
            break
        lo, hi = case["X"].cell_boxes(q)
        at = np.clip(np.floor((x - lo) / (hi - lo) * size).astype(int), 0, size - 1)
        piece = np.ravel_multi_index(tuple(at.T), reach.pieces)
        u = reach.inputs[reach.chosen[reach.first[q] + policy[q], piece]]
        x = case["f"](x, u) + case["noise"](rng, len(x))
    return won / runs


# ---------------------------------------------------------------------------------- the parts
def factor_part():
    """Eq. (10) on one example, and the printed systems with one time step."""
    half, off, need, J = np.array([PI / 32, 0.2]), np.array([0, 0.1]), 0.01, 1.0
    r = [np.min(k * half - off) for k in (1, 2)]
    print("Eq. (10): one cell of the pendulum's grid, successor 0.1 above the centre, needed")
    print(f"radius {need}: factor {(J * need - r[0]) / (r[1] - r[0]) + 1:.3f}, but the scaled cell "
          f"holds the ball only from {np.max((J * need + off) / half):.3f} on")  # fmt: skip
    print("One time step as printed: smallest factor of all cells, and enabled inputs")
    one = {
        "pendulum": (pendulum, pendulum_slopes(1), 17.5 * np.linspace(-1, 1, 315), 17.5),
        "oscillator": (oscillator, oscillator_slopes(1), np.linspace(-1, 1, 121), 1.0),
    }
    for name, (f, slopes, u, size) in one.items():
        case = CASES[name] | dict(f=f, slopes=slopes, inputs=u[:, None], size=[size])
        r = factors(case, 3.0)
        n = [int((r.scale <= L).sum()) for L in (1, case["Lambda"])]
        print(f"  {name:10s}  smallest {r.scale.min():.4f}   Lambda 1: {n[0]}   "
              f"Lambda {case['Lambda']}: {n[1]:,} (printed {case['printed'][0]:,})")  # fmt: skip


def table_cell(name, printed_maps):
    """The cell whose five colours are closest to the row of Table 1."""
    found = np.stack([printed_maps[f"{name[:3]}_{m[0]}"] for m in MAPS])
    gap = np.abs(found - np.array(CASES[name]["table"])[:, None, None]).max(axis=0)
    return int(np.argmin(gap)), gap.min()


def map_part(names, wanted, ours, printed_maps):
    """Our maps next to the paper's."""
    out = {}
    print("\nProbability to reach the goal: average over the cells, and in the cell of Table 1")
    print("  figure     samples  interval         Lambda   paper  source  difference   Table 1  "
          "source" + ("    ddma: average  Table 1" if ours else ""))  # fmt: skip
    for name in names:
        case = CASES[name]
        reach = {False: factors(case)}
        cell, gap = table_cell(name, printed_maps)
        x0 = np.mean(case["X"].cell_boxes(np.array([cell])), axis=0)[0]
        k, t = case["printed"]
        print(f" {name}: cell of Table 1 around ({x0[0]:.2f}, {x0[1]:.2f}), colours within "
              f"{gap:.3f}; inputs {reach[False].scale.size:,} (paper {k:,})")  # fmt: skip
        for m, (key, n, interval, unit, figures) in enumerate(MAPS):
            if key not in wanted:
                continue
            if unit not in reach:
                reach[unit] = factors(case, 1.0)
            paper = printed_maps[f"{name[:3]}_{key}"].ravel()
            a, b = bounds(case, reach[unit], n, interval)
            v = b.lower[:-1]
            line = (f"  {figures[list(CASES).index(name)]:9s} {n:8,}  {interval:15s} "
                    f"{1.0 if unit else case['Lambda']:6.1f}   {paper.mean():.3f}   {v.mean():.3f}"
                    f"       {np.abs(v - paper).mean():.3f}     {case['table'][m]:.3f}   "
                    f"{v[cell]:.3f}")  # fmt: skip
            out[name, key] = (paper, v)
            if ours and interval == "clopper_pearson":
                sound, c = bounds(case, reach[unit], n, interval, "ddma")
                w = c.lower[:-1]
                line += f"            {w.mean():.3f}    {w[cell]:.3f}"
                out[name, key] += (w,)
            print(line, flush=True)
            if key == "cp10":
                rate = simulate(case, reach[unit], b, x0)
                print(
                    f"             transitions {a.method.parameters['intervals']:,} (paper {t:,});"
                    f" 10,000 runs from the centre of the cell reach the goal: {rate:.3f}"
                )
                if ours:
                    rate = simulate(case, reach[unit], c, x0)
                    print(f"             with ddma's controller: {rate:.3f}; confidence "
                          f"{sound.guarantees[0].confidence:.0%}")  # fmt: skip
    return out


def other_readings(printed_maps):
    """The printed oscillator noise, and one radius for all coordinates."""
    print(
        "\nOther readings (10,000 samples, Clopper-Pearson, source's rule), average over the cells"
    )
    case = CASES["oscillator"]
    _, b = bounds(case, factors(case), 10_000, noise=lambda rng, n: rng.normal(0, 0.5, (n, 2)))
    print(f"  oscillator, covariance 0.25 as printed: {b.lower[:-1].mean():.3f} "
          f"(paper {printed_maps['osc_cp10'].mean():.3f})")  # fmt: skip
    case = CASES["pendulum"]
    for scale, label in (("ball", "one radius, exact factor"), ("secant", "one radius, eq. (10)")):
        reach = factors(case, scale=scale)
        _, b = bounds(case, reach, 10_000)
        print(f"  pendulum, {label}: {b.lower[:-1].mean():.3f} "
              f"(paper {printed_maps['pen_cp10'].mean():.3f}), smallest factor "
              f"{reach.scale.min():.3f}")  # fmt: skip


def figure(maps, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(8.5, 7.6), constrained_layout=True)
    for row, name in zip(axes, CASES):
        X = CASES[name]["X"]
        extent = [X.lo[0], X.hi[0], X.lo[1], X.hi[1]]
        for ax, v, title in zip(row, maps[name, "cp10"], ("paper", "source's rule", "ddma")):
            image = ax.imshow(v.reshape(X.shape).T, origin="lower", extent=extent, vmin=0, vmax=1,
                              aspect="auto", cmap="viridis")  # fmt: skip
            ax.set_title(f"{name}, {title}", fontsize=9)
    fig.colorbar(image, ax=axes, label="guaranteed probability to reach the goal", shrink=0.6)
    fig.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    with np.load(HERE / "data" / "l4dc2025_nazeri.npz") as data:
        printed_maps = {k: data[k] / 255 for k in data.files}
    factor_part()
    if args.full:
        maps = map_part(list(CASES), [m[0] for m in MAPS], True, printed_maps)
        other_readings(printed_maps)
        if not args.no_plot:
            figure(maps, HERE / "results" / "l4dc2025_nazeri.png")
    else:
        map_part(["car"], ["cp1", "sc1"], False, printed_maps)
        map_part(["pendulum"], ["cp1"], True, printed_maps)


if __name__ == "__main__":
    main()
