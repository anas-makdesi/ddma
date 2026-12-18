"""Makdesi, Girard, Fribourg, ADHS 2024 (``makdesi2024online``), Sec. 5: online learning for
safe MPC with the compatible models approach, unicycle visiting four regions.

What the source reports (read in papers/makdesi2024online.pdf, HAL hal-04577237):

- System (17): Euler step dT = 0.2 s of x' = v cos(theta) + d1, y' = v sin(theta) + d2,
  theta' = v / L tan(delta) + d3, L = 0.1 m, theta in [-pi, pi], delta in [-pi/4, pi/4],
  v in (0, 2], d in [-0.05, 0.05]^3; theta, delta, v partitioned into 40 cells each; the
  5 x 5 m workspace into 50 x 50 cells.
- Offline: |K| = 10^4 transitions with v in (0, 1]; over-approximation with an 11 x 11 window
  (Fig. 2; average update time 1.7 ms per component); maximal control invariant set and
  safe inputs on the finite-state model (424 s); compatible estimates from the offline data
  (Fig. 3a; average update 80 ms per component; Gaussian weights, eta(k) = step / k,
  step = 1e-3).
- Online: visit red, yellow, green, blue in that order, ten times (Fig. 4), MPC cost
  J = sum_i ||x(i|t) - x_f|| + 1 / v(i|t), x_f the centre of the next region, switched
  when the robot touches the region; models updated with the data collected online
  (Fig. 3b: the estimate learnt at higher speeds); safe throughout.

Not in the source, chosen here (and listed in the method page):

- Regions and obstacles are drawn only in Fig. 4. Read off the figure (its walls are drawn
  one cell outside [0, 5]^2, an offset of 0.1 m that is removed here): red [0, 1] x [1, 2],
  yellow [4, 5] x [3, 4], green [0, 1] x [3, 4], blue [4, 5] x [1, 2], obstacles
  [0, 1.5] x [2, 3] and [3.5, 5] x [2, 3].
- Derivative bounds (not printed): the true global ones of (17) on the stated ranges,
  |d/dtheta| <= 2 and |d/dv| <= 1 for x' and y', d theta'/dv in [-10, 10],
  d theta'/d delta in [0, 40], times dT for the Euler increment.
- The offline over-approximation uses every data point on the whole grid (ADHS Prop. 1;
  ddma ``update``, with the cones of eqs. (7)-(8) per cell, ``local="slab"``); online
  updates use the 11 x 11 window (eqs. (9)-(10), ``update_local`` with window 5).
- Data drawn uniformly (theta, delta, v in (0, 1], positions irrelevant), disturbances
  uniform; MPC horizon N = 5; the MPC is solved by sampling (CompatibleMPC); start at the
  centre of the red region heading east; Gaussian width 2.5 cells; an estimate vertex gets
  the midpoint of its compatible interval when it first becomes bounded.

Run:  python reproductions/adhs2024_online_mpc.py            (paper grid, ten laps, ~4 min)
      python reproductions/adhs2024_online_mpc.py --quick    (paper grid, one lap, ~1 min)
      add --no-plot to skip the figure (reproductions/results/adhs2024_online_mpc*.png)
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save  # noqa: E402

from ddma import BoundedDerivativeModel, RectangularPartition  # noqa: E402
from ddma.benchmarks import get as get_benchmark  # noqa: E402
from ddma.benchmarks.unicycle_mpc import DT, euler  # noqa: E402
from ddma.methods.compatible_mpc import (  # noqa: E402
    CompatibleModel,
    CompatibleMPC,
    IncrementSafety,
)
from ddma.methods.data_abstraction import affine_bounds  # noqa: E402

FIGS = Path(__file__).resolve().parent / "results"

#: regions in visiting order and obstacles, read off Fig. 4 (offset 0.1 m removed)
REGIONS = {
    "red": ((0.0, 1.0), (1.0, 2.0)),
    "yellow": ((4.0, 5.0), (3.0, 4.0)),
    "green": ((0.0, 1.0), (3.0, 4.0)),
    "blue": ((4.0, 5.0), (1.0, 2.0)),
}
OBSTACLES = (((0.0, 1.5), (2.0, 3.0)), ((3.5, 5.0), (2.0, 3.0)))
W_BAR = 0.05


def in_box(P, box):
    (a, b), (c, d) = box
    return (P[..., 0] >= a) & (P[..., 0] <= b) & (P[..., 1] >= c) & (P[..., 1] <= d)


def free(P):
    """True where the position lies in the workspace and in no obstacle (open obstacles)."""
    ok = (P[..., 0] >= 0) & (P[..., 0] <= 5) & (P[..., 1] >= 0) & (P[..., 1] <= 5)
    for (a, b), (c, d) in OBSTACLES:
        ok &= ~((P[..., 0] > a) & (P[..., 0] < b) & (P[..., 1] > c) & (P[..., 1] < d))
    return ok


def wrap(X):
    X = np.array(X, float, copy=True)
    X[..., 2] = np.mod(X[..., 2] + np.pi, 2 * np.pi) - np.pi
    return X


def derivative_bounds():
    """True global bounds of the Euler increment of (17) (dT times those of the field)."""
    A_lo, A_hi = np.zeros((3, 3)), np.zeros((3, 3))
    A_lo[0, 2] = A_lo[1, 2] = -2 * DT
    A_hi[0, 2] = A_hi[1, 2] = 2 * DT
    B_lo = np.array([[-1.0, 0], [-1, 0], [-10, 0]]) * DT
    B_hi = np.array([[1.0, 0], [1, 0], [10, 40]]) * DT
    return A_lo, A_hi, B_lo, B_hi


# Learning rule of the compatible estimate (paper erratum 21): the rate schedule of the
# authors' 2023 MATLAB code, step/sqrt(1 + k) with the count restarted for speeds above 1;
# step 0.121 = 1e-3 x 121, the size of the factor (2w + 1)^2 in the code's update line.
# The rule printed in the paper is {"schedule": "1/k", "step": 1e-3}.
LEARNING_RULE = {"schedule": "1/sqrt(1+k)", "step": 0.121}


def setup(cells=(50, 50, 40), inputs=(40, 40), n_data=10_000, seed=0, window=5):
    """Offline stage: data, over-approximation, compatible estimate, safety controller."""
    rng = np.random.default_rng(seed)
    entry = get_benchmark("unicycle_mpc_online")
    Xb, Ub = entry.sets["X"], entry.sets["U"]
    Px = RectangularPartition.uniform(Xb.lo, Xb.hi, list(cells))
    Pu = RectangularPartition.uniform(Ub.lo, Ub.hi, list(inputs))
    K = n_data
    X = np.c_[rng.uniform(0, 5, (K, 2)), rng.uniform(-np.pi, np.pi, K)]
    U = np.c_[rng.uniform(0, 1, K), rng.uniform(-np.pi / 4, np.pi / 4, K)]
    U[:, 0] = np.maximum(U[:, 0], 1e-9)  # v in (0, 1]
    Xn = euler(X, U, rng.uniform(-W_BAR, W_BAR, (K, 3)))
    out = {}
    t0 = time.perf_counter()
    model = BoundedDerivativeModel.from_data(
        X, U, Xn, RectangularPartition.product(Px, Pu), *derivative_bounds(),
        w_lo=-W_BAR * DT, w_hi=W_BAR * DT,
        g=lambda X, U: X, g_bounds=affine_bounds(np.eye(3), np.zeros((3, 2))),
        features=[[2, 3], [2, 3], [3, 4]], method="growth", local="slab",
    )  # fmt: skip
    out["time_overapproximation_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cm = CompatibleModel(model, window=window, sigma=2.5, **LEARNING_RULE).fit(X, U, Xn)
    out["time_estimate_offline_s"] = time.perf_counter() - t0
    out["time_estimate_per_point_component_ms"] = 1e3 * out["time_estimate_offline_s"] / (3 * K)
    centres = Px.cell_centers(Px.all_indices()).reshape(*Px.shape, 3)
    # a cell is safe when it lies in the workspace and meets no (open) obstacle
    lo, hi = Px.cell_bounds(Px.all_indices())
    lo, hi = lo.reshape(*Px.shape, 3), hi.reshape(*Px.shape, 3)
    safe = np.ones(Px.shape, bool)
    for (a, b), (c, d) in OBSTACLES:
        safe &= ~((hi[..., 0] > a) & (lo[..., 0] < b) & (hi[..., 1] > c) & (lo[..., 1] < d))
    del centres
    t0 = time.perf_counter()
    ctrl = IncrementSafety.from_model(model, Px, Pu, safe, periodic=[2])
    out["time_safety_s"] = time.perf_counter() - t0
    out["n_safe_cells"] = int(safe.sum())
    out["n_invariant_cells_offline"] = int(ctrl.domain.sum())
    out["compatible_offline"] = cm.is_compatible()
    return model, cm, ctrl, Px, Pu, out


def true_rates(Z_theta_v, Z_v_delta):
    """True right-hand sides of (17) without disturbance: x', y' at (theta, v), theta' at
    (v, delta)."""
    th, v = Z_theta_v[:, 0], Z_theta_v[:, 1]
    v2, de = Z_v_delta[:, 0], Z_v_delta[:, 1]
    return v * np.cos(th), v * np.sin(th), v2 / 0.1 * np.tan(de)


def model_quality(model, cm, seed=7, n=20_000):
    """Mean width of the over-approximation (in m/s or rad/s, i.e. divided by dT) over the
    cells with v > 1, and RMS error of the estimate against the true field at random points
    with v in (1, 2] and with v in (0, 1], per output (x', y', theta')."""
    rng = np.random.default_rng(seed)
    widths = []
    for f, comp in model.components:
        e = comp.partition.edges[f.index(3)]
        hi_v = e[1:] > 1.0 + 1e-12
        wdt = np.moveaxis(comp.upper - comp.lower, f.index(3), 0)[hi_v] / DT
        widths.append(float(np.mean(wdt)))
    rmse = {}
    for name, (a, b) in {"v_above_1": (1.0, 2.0), "v_below_1": (0.0, 1.0)}.items():
        th = rng.uniform(-np.pi, np.pi, n)
        v = rng.uniform(a, b, n)
        de = rng.uniform(-np.pi / 4, np.pi / 4, n)
        truth = true_rates(np.c_[th, v], np.c_[v, de])
        est = [cm.estimates[0](np.c_[th, v]), cm.estimates[1](np.c_[th, v]),
               cm.estimates[2](np.c_[v, de])]  # fmt: skip
        rmse[name] = [float(np.sqrt(np.nanmean((e_ / DT - t) ** 2))) for e_, t in zip(est, truth)]
    return widths, rmse


def bounded_share(model, Pu, v_min=1.0):
    """Share of (theta, v) cells with v > v_min (x and y outputs) and of (v, delta) cells
    (theta output) where the over-approximation is bounded."""
    v_edges = Pu.edges[0]
    hi_v = v_edges[1:] > v_min + 1e-12
    res = []
    for f, comp in model.components:
        b = np.isfinite(comp.lower) & np.isfinite(comp.upper)
        axis_v = f.index(3)
        b = np.moveaxis(b, axis_v, 0)[hi_v]
        res.append(float(b.mean()))
    return res


def run_online(model, cm, ctrl, laps=10, seed=1, horizon=5, n_samples=256, max_steps=None):
    """The online experiment: MPC with the compatible estimate, data collected and both
    models updated at every step, the invariant set grown by Alg. 1."""
    rng = np.random.default_rng(seed)
    U = ctrl.U
    order = list(REGIONS)
    target = 0

    def cost(Xp, Us):
        xf = np.array([np.mean(REGIONS[order[target]][0]), np.mean(REGIONS[order[target]][1])])
        d = np.linalg.norm(Xp[:, 1:, :2] - xf, axis=2).sum(1)
        return d + (1.0 / np.maximum(Us[:, :, 0], 1e-3)).sum(1)

    def sample_inputs(rng_, M, N):
        return U.lo + rng_.random((M, N, 2)) * (U.hi - U.lo)

    mpc = CompatibleMPC(
        cm, ctrl, in_safe=lambda X: free(X[:, :2]), cost=cost, sample_inputs=sample_inputs,
        horizon=horizon, n_samples=n_samples, normalize=wrap,
    )  # fmt: skip
    x = np.array([0.5, 1.5, 0.0])
    if not ctrl.contains(x)[0]:
        raise RuntimeError("start state outside the invariant set")
    traj, inputs, visits = [x.copy()], [], []
    t_mpc, t_model, t_est, t_grow, grown, unsafe = [], [], [], [], 0, 0
    step = 0
    n_x = 3
    while len(visits) < 4 * laps and (max_steps is None or step < max_steps):
        step += 1
        t0 = time.perf_counter()
        res = mpc.solve(x, rng)
        t_mpc.append(time.perf_counter() - t0)
        u = res.u
        u = np.array([max(u[0], 1e-3), u[1]])  # v in (0, 2]
        xn_raw = euler(x[None], u[None], rng.uniform(-W_BAR, W_BAR, (1, n_x)))[0]
        # learn from the transition before theta is reduced modulo 2 pi
        t0 = time.perf_counter()
        before = len(model.changed_boxes)
        model.update_local(x[None], u[None], xn_raw[None], cm.window)
        changed = model.changed_boxes[before:]
        t_model.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        Z, Y = model._component_data(x[None], u[None], xn_raw[None])
        for i, ((f, _), est) in enumerate(zip(model.components, cm.estimates)):
            # the authors' code restarts the rate count for speeds above the offline range
            est.update(Z[:, f], Y[:, i], count="fast" if u[0] > 1.0 else None)
        cm.refresh_changed(changed)
        t_est.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        grown += ctrl.grow(ctrl.changed_pairs(changed))
        t_grow.append(time.perf_counter() - t0)
        x = wrap(xn_raw)
        unsafe += int(not free(x[None, :2])[0])
        traj.append(x.copy())
        inputs.append(u)
        if in_box(x[None, :2], REGIONS[order[target]])[0]:
            visits.append((step, order[target]))
            target = (target + 1) % 4
    return {
        "trajectory": np.array(traj),
        "inputs": np.array(inputs),
        "visits": visits,
        "n_steps": step,
        "n_unsafe_states": unsafe,
        "cells_added_online": grown,
        "time_mpc_ms": 1e3 * float(np.mean(t_mpc)),
        "time_model_update_per_component_ms": 1e3 * float(np.mean(t_model)) / 3,
        "time_estimate_update_per_component_ms": 1e3 * float(np.mean(t_est)) / 3,
        "time_grow_ms": 1e3 * float(np.mean(t_grow)),
    }


def figures(model, est_before, cm, run, Pu, path):
    """Figs. 2-4 analogues: over-approximation bounds (offline), theta' estimate before
    and after the online data, trajectory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 9))
    names = ["x'", "y'", "theta'"]
    for i, (_, comp) in enumerate(model.components):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        P = comp.partition
        c0 = 0.5 * (P.edges[0][1:] + P.edges[0][:-1])
        c1 = 0.5 * (P.edges[1][1:] + P.edges[1][:-1])
        A, B = np.meshgrid(c0, c1, indexing="ij")
        for arr in (comp.lower, comp.upper):
            Zs = np.where(np.isfinite(arr), arr / DT, np.nan)
            ax.plot_wireframe(A, B, Zs, rstride=2, cstride=2, linewidth=0.5)
        ax.set_title(f"over-approximation of {names[i]} (offline)")
        ax.set_xlabel(["theta", "theta", "v"][i])
        ax.set_ylabel(["v", "v", "delta"][i])
    for k, (vals, title) in enumerate(
        ((est_before, "estimate of theta' (offline data)"),
         (cm.estimates[2].values, "estimate of theta' (after online data)"))
    ):  # fmt: skip
        ax = fig.add_subplot(2, 3, 4 + k, projection="3d")
        P = cm.estimates[2].partition
        A, B = np.meshgrid(P.edges[0], P.edges[1], indexing="ij")
        ax.plot_surface(A, B, vals / DT, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("v")
        ax.set_ylabel("delta")
    ax = fig.add_subplot(2, 3, 6)
    colours = {"red": "red", "yellow": "gold", "green": "green", "blue": "blue"}
    for name, ((a, b), (c, d)) in REGIONS.items():
        ax.add_patch(plt.Rectangle((a, c), b - a, d - c, color=colours[name], alpha=0.6))
    for (a, b), (c, d) in OBSTACLES:
        ax.add_patch(plt.Rectangle((a, c), b - a, d - c, color="black"))
    T = run["trajectory"]
    ax.plot(T[:, 0], T[:, 1], color="orange", linewidth=0.6)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")
    ax.set_title(f"trajectory ({len(run['visits'])} visits)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(quick=False, plot=True):
    laps = 1 if quick else 10
    model, cm, ctrl, Px, Pu, out = setup()
    out["bounded_share_v_above_1_offline"] = bounded_share(model, Pu)
    w0, r0 = model_quality(model, cm)
    out["overapprox_width_v_above_1_offline"] = w0
    out["estimate_rmse_offline"] = r0
    v_allowed_before = max_allowed_speed(ctrl, Pu)
    est_before = cm.estimates[2].values.copy()
    run = run_online(model, cm, ctrl, laps=laps)
    out.update({k: v for k, v in run.items() if k not in ("trajectory", "inputs", "visits")})
    out["visits"] = len(run["visits"])
    out["laps"] = laps
    out["bounded_share_v_above_1_online"] = bounded_share(model, Pu)
    w1, r1 = model_quality(model, cm)
    out["overapprox_width_v_above_1_online"] = w1
    out["estimate_rmse_online"] = r1
    lap_ends = [0] + [run["visits"][k][0] for k in range(3, len(run["visits"]), 4)]
    out["mean_speed_per_lap"] = [
        float(run["inputs"][a:b, 0].mean()) for a, b in zip(lap_ends[:-1], lap_ends[1:])
    ]
    out["max_speed_applied"] = float(run["inputs"][:, 0].max())
    out["max_allowed_speed_offline"] = v_allowed_before
    out["max_allowed_speed_online"] = max_allowed_speed(ctrl, Pu)
    out["n_invariant_cells_online"] = int(ctrl.domain.sum())
    out["compatible_online"] = cm.is_compatible()
    out["controller_invariant_online"] = ctrl.check()
    name = "adhs2024_online_mpc" + ("_quick" if quick else "")
    save(name, out)
    if plot:
        figures(model, est_before, cm, run, Pu, FIGS / f"{name}.png")
    report(out)
    return out


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    return str(v)


def report(out):
    """Print the results; times carry a unit (s or ms) so check_numbers masks them."""
    for k, v in out.items():
        if k == "visits_list":
            continue
        if k.startswith("time_"):
            unit = "ms" if k.endswith("_ms") else "s"
            print(f"{k}: {v:.3g} {unit}")
        else:
            print(f"{k}: {_fmt(v)}")


def max_allowed_speed(ctrl, Pu, n_cells=400, seed=0):
    """Largest upper edge of v over the inputs allowed at random cells of the domain."""
    rng = np.random.default_rng(seed)
    cells = np.flatnonzero(ctrl.domain.ravel())
    pick = rng.choice(cells, min(n_cells, cells.size), replace=False)
    vmax = 0.0
    cum = ctrl._tables(ctrl.domain)
    free_, s = ctrl._split(pick)
    p = np.arange(ctrl.n_in)
    ok = ctrl._ok(cum, [f[:, None] for f in free_], s[:, None], p[None, :])
    v_hi = Pu.cell_bounds(Pu.all_indices())[1][:, 0]
    if ok.any():
        vmax = float(v_hi[np.nonzero(ok)[1]].max())
    return vmax


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, plot="--no-plot" not in sys.argv)
