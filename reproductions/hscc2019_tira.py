"""Meyer, Devonport and Arcak, HSCC 2019, "TIRA: Toolbox for Interval Reachability Analysis"
([meyer2019tira]), Sec. 5, recomputed with ``ddma.interval_reachability``.

The n-link traffic network of the source's Sec. 5 (a diverge junction, after Coogan and
Arcak's benchmark): x is the vehicle density per link, x' = f(x) + p with
k(x) = min(c, v x1, 2 w (xbar - x2), 2 w (xbar - x3)),
l(x_i, x_j) = min(c, v x_i, w (xbar - x_j) / beta) (no downstream term for the last two links),
f1 = -k / T, f_i = (k / 2 - l(x_i, x_{i+2})) / T for i = 2, 3,
f_i = (beta l(x_{i-2}, x_i) - l(x_i, x_{i+2})) / T for i >= 4,
T = 30, c = 40, v = 0.5, xbar = 320, w = 1/6, beta = 3/4, inflow p1 in [4/3, 2], p_i = 0
(i >= 2), time range [0, 30] s.

1. **n = 3, Fig. 2.** Initial box [150, 200] x [180, 300] x [100, 220]. The source shows the
   four boxes (contraction/growth bound, continuous-time mixed monotonicity, sampled-data
   mixed monotonicity with interval-arithmetic and with sampled sensitivity bounds) and
   1000 sampled successors in a figure without coordinates (Table 1 gives only the run
   times: C/GB 0.13 s, MM 0.050 s, SDMM (IA) 0.28 s, SDMM (S/F) 7.0 s), so this script prints the
   boxes and checks that each contains 1000 sampled successors (constant inflow; the
   sampled-data method covers only constant inputs).
2. **n = 99, Table 1.** Initial box [100, 200]^99. The source reports run times only
   (C/GB 0.37 s, MM 4.4 s, SDMM (IA) 338 s, of which 332 s for the interval matrix
   exponential; sampling skipped). Times here are on other hardware and are masked by
   check_numbers; the script prints the boxes of the first three links. The sampled-data
   method with interval sensitivity runs with ``--full`` (about a minute).

3. **Scalability claim of Sec. 5** (reproduced with our own data: the Jacobian bounds below
   are derived here). At n = 21 and 40 (60 with ``--full``) the script times the three
   methods and splits SDMM (IA) into the interval matrix exponential and the box image
   (``sdmm_cost_split``); the source's claim that the exponential dominates holds (its
   share is printed as yes/no; times are hardware-specific and masked).

The source omits the Jacobian bounds it gave TIRA ("omitted in this paper due to space
limitation"). This script derives global bounds of the (Clarke) generalised Jacobian of the
min functions: dk/dx1 in [0, v], dk/dx2, dk/dx3 in [-2w, 0], dl/dx_i in [0, v],
dl/dx_j in [-w/beta, 0] (inferred, not from the source). f is not differentiable.
Mixed monotonicity needs only these bounds on the generalised Jacobian (f is Lipschitz);
the growth bound (Reissig et al. Thm. VIII.5, stated for C^1 f) and the sensitivity bounds
(sensitivities do not exist everywhere) need a smoothing or limit argument that neither the
source nor this script writes down [inferred]. The source applies them anyway ("it does not
need the dynamics to be continuously differentiable", Sec. 5).

Run:  python reproductions/hscc2019_tira.py [--full] [--plot]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from ddma.interval_reachability import (
    GrowthBoundReachability,
    JacobianBounds,
    MixedMonotoneReachability,
    SampledDataMixedMonotone,
    ode_flow,
    sensitivity_bounds_interval,
    sensitivity_bounds_sampled,
)
from ddma.symbolic import LipschitzGrowthBound, lipschitz_matrix

T, C, V, XBAR, W_, BETA = 30.0, 40.0, 0.5, 320.0, 1 / 6, 0.75
TAU = 30.0


def traffic(n: int):
    """``(f, bounds)``: the vector field f(x, u, p) (rows) and global Jacobian bounds."""

    def f(x, u, p):
        k = np.minimum.reduce(
            [
                np.full(x.shape[0], C),
                V * x[:, 0],
                2 * W_ * (XBAR - x[:, 1]),
                2 * W_ * (XBAR - x[:, 2]),
            ]
        )

        def l_(i):  # l(x_i, x_{i+2}), 0-based i
            terms = [np.full(x.shape[0], C), V * x[:, i]]
            if i + 2 < n:
                terms.append(W_ * (XBAR - x[:, i + 2]) / BETA)
            return np.minimum.reduce(terms)

        out = np.empty_like(x)
        out[:, 0] = -k / T
        for i in (1, 2):
            out[:, i] = (k / 2 - l_(i)) / T
        for i in range(3, n):
            out[:, i] = (BETA * l_(i - 2) - l_(i)) / T
        return out + p

    lo, hi = np.zeros((n, n)), np.zeros((n, n))

    def add(row, j, a, b, s):  # row gets s * [a, b] / T in column j
        lo[row, j] += min(s * a, s * b) / T
        hi[row, j] += max(s * a, s * b) / T

    for j, (a, b) in {0: (0, V), 1: (-2 * W_, 0), 2: (-2 * W_, 0)}.items():  # k
        add(0, j, a, b, -1.0)
        for i in (1, 2):
            add(i, j, a, b, 0.5)

    def add_l(row, i, s):  # s * l(x_i, x_{i+2}) / T
        add(row, i, 0, V, s)
        if i + 2 < n:
            add(row, i + 2, -W_ / BETA, 0, s)

    for i in (1, 2):
        add_l(i, i, -1.0)
    for i in range(3, n):
        add_l(i, i - 2, BETA)
        add_l(i, i, -1.0)
    J = JacobianBounds(
        lo, hi, np.eye(n), np.eye(n),
        origin="global bounds of the generalised Jacobian of the min functions (derived here)",
    )  # fmt: skip
    return f, J


def inflow(n):
    return np.r_[4 / 3, np.zeros(n - 1)], np.r_[2.0, np.zeros(n - 1)]


def methods(n, xl, xh, *, sdmm_ia=True, sampled=False):
    f, J = traffic(n)
    W = inflow(n)
    flow = ode_flow(f, TAU)
    out = {}
    t = time.perf_counter()
    gb = LipschitzGrowthBound(lipschitz_matrix(J.x_lo, J.x_hi), TAU, w_bar=(W[1] - W[0]) / 2)
    box = GrowthBoundReachability(flow, gb, W, n_w=n).box_image(xl, xh)
    out["C/GB"] = box + (time.perf_counter() - t,)
    t = time.perf_counter()
    box = MixedMonotoneReachability(f, J, W, continuous=True, tau=TAU).box_image(xl, xh)
    out["CTMM"] = box + (time.perf_counter() - t,)
    if sdmm_ia:
        t = time.perf_counter()
        S = sensitivity_bounds_interval(J, TAU)
        box = SampledDataMixedMonotone(flow, S, W).box_image(xl, xh)
        out["SDMM (IA)"] = box + (time.perf_counter() - t,)
    if sampled:
        t = time.perf_counter()
        S = sensitivity_bounds_sampled(flow, xl[0], xh[0], None, W, n_w=n, n_samples=200, rng=0)
        box = SampledDataMixedMonotone(flow, S, W).box_image(xl, xh)
        out["SDMM (S)"] = box + (time.perf_counter() - t,)
    return out, flow, W


def sdmm_cost_split(n: int) -> dict:
    """Run times (s) of the scalability claim of Sec. 5 at dimension ``n`` (initial box
    [100, 200]^n): C/GB, CTMM, and SDMM (IA) split into the interval matrix exponential
    (``sensitivity_bounds_interval``) and the box image itself (Prop. 9). The source: SDMM
    (IA) "appears to have a much worse scalability than the other two", but "most of its
    computation time corresponds to the interval arithmetic evaluating the Taylor series of
    a n x n interval matrix exponential (332 seconds) while the reachable set
    over-approximation itself (as in Proposition 9) only takes 5.4 seconds" (n = 99)."""
    xl, xh = np.full((1, n), 100.0), np.full((1, n), 200.0)
    res, flow, W = methods(n, xl, xh, sdmm_ia=False)
    _, J = traffic(n)
    t = time.perf_counter()
    S = sensitivity_bounds_interval(J, TAU)
    t_exp = time.perf_counter() - t
    t = time.perf_counter()
    SampledDataMixedMonotone(flow, S, W).box_image(xl, xh)
    t_img = time.perf_counter() - t
    return {"C/GB": res["C/GB"][2], "CTMM": res["CTMM"][2], "SDMM exp": t_exp,
            "SDMM image": t_img}  # fmt: skip


def fmt(v):
    return "[" + ", ".join(f"{a:7.2f}" for a in v) + "]"


def main():
    full = "--full" in sys.argv
    print("Meyer, Devonport and Arcak, HSCC 2019 (TIRA), Sec. 5: traffic network\n")
    n = 3
    xl = np.array([[150.0, 180.0, 100.0]])
    xh = np.array([[200.0, 300.0, 220.0]])
    res, flow, W = methods(n, xl, xh, sampled=True)
    rng = np.random.default_rng(1)
    X0 = xl + (xh - xl) * rng.random((1000, n))
    P = W[0] + (W[1] - W[0]) * rng.random((1000, n))
    Y = flow(X0, None, P)
    print("1. n = 3, initial box [150, 200] x [180, 300] x [100, 220], t in [0, 30] s (Fig. 2)")
    print(f"  1000 sampled successors: lo {fmt(Y.min(0))}  hi {fmt(Y.max(0))}")
    for name, (lo, hi, dt) in res.items():
        inside = np.all((Y >= lo) & (Y <= hi))
        vol = float(np.prod(hi - lo))
        print(f"  {name:10s} lo {fmt(lo[0])}  hi {fmt(hi[0])}  volume {vol:10.4g}  "
              f"contains samples: {'yes' if inside else 'NO'}  time {dt:.3f} s")  # fmt: skip
    print("  (the source shows these boxes only in a figure; sampled sensitivity bounds are not "
          "a bound, book Sec. 5.3)")  # fmt: skip
    print("\n2. n = 99, initial box [100, 200]^99 (Table 1: times only; first three links shown)")
    n = 99
    xl = np.full((1, n), 100.0)
    xh = np.full((1, n), 200.0)
    res, _, _ = methods(n, xl, xh, sdmm_ia=full)
    for name, (lo, hi, dt) in res.items():
        print(f"  {name:10s} lo {fmt(lo[0, :3])}  hi {fmt(hi[0, :3])}  mean width "
              f"{float(np.mean(hi - lo)):8.2f}  time {dt:.3f} s")  # fmt: skip
    if not full:
        print("  SDMM (IA): run with --full (about a minute; reported 338 s)")
    print("  reported times (1.7 GHz laptop): C/GB 0.37 s, MM 4.4 s, SDMM (IA) 338 s")
    print("\n3. Scalability claim of Sec. 5 with the Jacobian bounds derived here (times in s)")
    for m in (21, 40) + ((60,) if full else ()):
        c = sdmm_cost_split(m)
        share = c["SDMM exp"] / (c["SDMM exp"] + c["SDMM image"])
        print(
            f"  n = {m:3d}: C/GB {c['C/GB']:.3f} s, CTMM {c['CTMM']:.3f} s, interval matrix "
            f"exponential {c['SDMM exp']:.3f} s, SDMM box image {c['SDMM image']:.3f} s; "
            f"exponential above 80 % of SDMM (IA): {'yes' if share > 0.8 else 'NO'}"
        )
    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt

        res, _, _ = methods(
            3, np.array([[150.0, 180.0, 100.0]]), np.array([[200.0, 300.0, 220.0]]), sampled=True
        )
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(Y[:, 0], Y[:, 1], "k.", ms=2, label="sampled successors")
        for name, (lo, hi, _) in res.items():
            ax.add_patch(plt.Rectangle(lo[0, :2], *(hi - lo)[0, :2], fill=False, label=name, lw=1.5,
                                       color=f"C{list(res).index(name)}"))  # fmt: skip
        ax.autoscale()
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig("reproductions/results/hscc2019_tira_fig2.png", dpi=150)
        print("figure: reproductions/results/hscc2019_tira_fig2.png")


if __name__ == "__main__":
    main()
