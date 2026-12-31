"""Reissig and Rungger, IEEE TAC 64(6) (2019), Secs. VIII-B and VIII-C: the inverted pendulum
(entry time with running cost u^2) and the homicidal chauffeur (minimum time)
(``reissig2019symbolic``, Figs. 5 and 6).

What the source reports (read in arXiv 1709.07333):

- Pendulum (Sec. VIII-B): dx1 = x2, dx2 in sin(x1) + u cos(x1) - 2 kappa x2 + [-w, w],
  kappa = 0.01, w = 0.1, u in [-2, 2], tau = 0.2, K = ]-2 pi, 2 pi[ x ]-3, 3[ (its
  complement is an obstacle), target D = {63 x1^2 + 12 x1 x2 + 56 x2^2 < 42}, running cost
  u^2 per step on K (inf off K), terminal cost 0 on D. (A5): A1 = [[0, 1], [2.25, -0.02]].
  Four abstractions (eta, mu, k) = ((0.08, 0.08), 0.2, 1), ((0.04, 0.04), 0.15, 2),
  ((0.02, 0.02), 0.1, 3), ((0.01, 0.01), 0.05, 4), theta = 1, built in 0.5, 8.5, 139 and
  4715 s. Fig. 5: closed-loop cost bounds 47.68 (C1) and 17.65 (C4) at the initial state,
  which is only marked in the figure (a dot in the trajectory panel; the value panel is the
  cross-section x2 = 0).
- Homicidal chauffeur (Sec. VIII-C, after Isaacs 1965): dx = -y u + v1, dy = x u - 1 + v2,
  |u| <= 1, pedestrian velocity ||v||_inf <= 0.3 (the source's balls use the infinity
  norm, Sec. VII-A), tau = 0.1, K = ]-5, 5[^2, target
  D = {x^2 + y^2 < 0.9}, minimum time. (A5): A1 = [[0, 1], [1, 0]], gamma = 0 (exact
  nominal solution). Four abstractions ((0.03, 0.03), 0.2, 1), ((0.02, 0.02), 0.1, 2),
  ((0.015, 0.015), 0.1, 3), ((0.01, 0.01), 0.05, 4), theta = 2, built in 3.5, 34, 133 and
  1851 s. Fig. 6 (cross-section y = 0, x in [-4.5, 4.5]): worst-case capture times
  bounded by 17.0 s (C1) and 5.3 s (C4) at the initial states (only marked in the
  figure). The caption names a capture radius of 0.3, which is x^2 + y^2 < 0.09, not the
  printed 0.9: both readings are run here.

The source builds its abstractions with the method of Rungger and Reissig, CDC 2017
(inter-sample subdivision k, hyper-interval splitting theta, validated Taylor integrator
with error gamma), which ddma does not have. This script uses ddma's growth-bound grids
(Reissig, Weber, Rungger 2017, Thm. VIII.5) with the source's A1 as the Lipschitz matrix,
the source's eta (cells of width at most eta covering K exactly) and input points spaced
by mu, and the source's costs, bounded over the cells as in ddma.cell_costs (cells inside D
are targets; cells meeting the complement of the open K have running cost inf). The values
come from Algorithm 1 (ddma.optimal_control). For the chauffeur, time to target is tau
times the number of steps, which ddma.reach_avoid computes with much less memory (equal to
Algorithm 1 with cost tau per step, checked here on the first grid; finding F-124).

The initial states are not printed; they were read off the vector drawings of Figs. 5-6
(PDF drawing commands, error below 1e-4): pendulum (x1, x2) = (-pi, 0); chauffeur: car at
(0, 0) heading +x and pedestrian at (1, 3) in world coordinates, which is (x, y) = (-3, 1) in
the source's car-fixed frame (y along the car's velocity, since dy/dt = -1 at u = v = 0; the
mirror image (3, 1) has the same value by the symmetry x -> -x, u -> -u, v1 -> -v1). The
script prints ddma's bounds there, and also the largest finite bound on the line x2 = 0
(pendulum) and over the won region (chauffeur). The pendulum's nominal step is
not validated, so its growth bound is marked uncertified and the cost guarantee is
conditional. Closed loops from sample states check that the
bounds hold (sampled, disturbance held per step; the pendulum's nominal step is classical
Runge-Kutta without an error bound, as in SCOTS).

Run:  python reproductions/tac2019_reissig_examples.py           (pendulum grids 1-2,
                                                                  chauffeur grids 1-4)
      python reproductions/tac2019_reissig_examples.py --quick   (pendulum grid 1,
                                                                  chauffeur grids 1-2)
      python reproductions/tac2019_reissig_examples.py --full    (adds pendulum grid 3,
                                                                  about 1 min more, 4 GB)
Pendulum grid 4 (754,000 cells x 81 inputs) needs about 60 GB with Algorithm 1 as listed
transitions; it is in docs/REPRODUCTION.md, "Not yet reproduced".
"""

import sys
import time
from pathlib import Path

import numpy as np

import ddma
from ddma.core import Box
from ddma.core.system.statespace import rk4_step
from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction

# ---------------------------------------------------------------- inverted pendulum
P_TAU, P_KAPPA, P_W = 0.2, 0.01, 0.1
P_LO, P_HI = np.array([-2 * np.pi, -3.0]), np.array([2 * np.pi, 3.0])
P_A1 = np.array([[0.0, 1.0], [2.25, -0.02]])
P_GRIDS = (((0.08, 0.08), 0.2), ((0.04, 0.04), 0.15), ((0.02, 0.02), 0.1), ((0.01, 0.01), 0.05))
P_REPORTED = {1: 47.68, 4: 17.65}
P_SUBSTEPS = 20

# ---------------------------------------------------------------- homicidal chauffeur
C_TAU, C_V = 0.1, 0.3
C_LO, C_HI = np.array([-5.0, -5.0]), np.array([5.0, 5.0])
C_A1 = np.array([[0.0, 1.0], [1.0, 0.0]])
C_GRIDS = (((0.03, 0.03), 0.2), ((0.02, 0.02), 0.1), ((0.015, 0.015), 0.1), ((0.01, 0.01), 0.05))
C_REPORTED = {1: 17.0, 4: 5.3}
C_RADII2 = (0.09, 0.9)  # caption's capture radius 0.3 (matches the bounds); printed 0.9
C_X0 = np.array([[-3.0, 1.0], [3.0, 1.0]])  # Fig. 6's start in the car frame, and its mirror


def pendulum_rhs(x, u, w):
    """Vector field of eq. (34) with the disturbance ``w`` (k, 1) added to dx2."""
    return np.stack(
        [x[:, 1], np.sin(x[:, 0]) + u[:, 0] * np.cos(x[:, 0]) - 2 * P_KAPPA * x[:, 1] + w[:, 0]],
        axis=1,
    )


def pendulum_step(x, u, w, substeps=P_SUBSTEPS):
    """Sampled pendulum: Runge-Kutta, input and disturbance held over tau."""
    return rk4_step(pendulum_rhs, x, u, w, P_TAU, substeps)


def in_ellipse(x):
    """The pendulum's target D."""
    return 63 * x[..., 0] ** 2 + 12 * x[..., 0] * x[..., 1] + 56 * x[..., 1] ** 2 < 42


def chauffeur_step(x, u, w=None, tau=C_TAU):
    """Exact solution of dx = -y u + v1, dy = x u - 1 + v2 over ``tau`` with u and the
    pedestrian velocity v = ``w`` held (v = 0 when ``w`` is None, the nominal step). With
    z = x + i y this is dz/dt = i u z + b, b = -i + v1 + i v2, so
    z(t) = e^{iut}(z0 - c) + c with c = i b / u for u != 0, and z0 + b t for u = 0
    [elementary]."""
    x = np.atleast_2d(x)
    z = x[:, 0] + 1j * x[:, 1]
    uu = np.broadcast_to(np.asarray(u, float).reshape(-1), z.shape)
    b = np.full(z.shape, -1j)
    if w is not None:
        w = np.atleast_2d(w)
        b = b + w[:, 0] + 1j * w[:, 1]
    out = z + b * tau
    nz = np.abs(uu) > 1e-12
    c = 1j * b[nz] / uu[nz]
    out[nz] = np.exp(1j * uu[nz] * tau) * (z[nz] - c) + c
    return np.stack([out.real, out.imag], axis=1)


def _cells(lo, hi, eta):
    return [int(np.ceil((hi[j] - lo[j]) / eta[j] - 1e-9)) for j in range(lo.size)]


def _boundary(A, lo, hi):
    """Cells meeting the complement of the open box ]lo, hi[ (they touch its boundary)."""
    cl, ch = A.X.cell_boxes(np.arange(A.n_states))
    e = 1e-12
    return np.any(cl <= lo + e, axis=1) | np.any(ch >= hi - e, axis=1)


def _corners(A):
    cl, ch = A.X.cell_boxes(np.arange(A.n_states))
    return [np.stack([a, b], 1) for a in (cl[:, 0], ch[:, 0]) for b in (cl[:, 1], ch[:, 1])]


def pendulum(eta, mu):
    """Sec. VIII-B on cells of width at most ``eta`` and input points spaced by ``mu``:
    (abstraction, controller, seconds)."""
    U = np.round(np.arange(-2.0, 2.0 + 1e-9, mu), 10)[:, None]
    # the nominal step is Runge-Kutta without an error bound: the growth bound does not cover
    # its error, so the guarantee is marked conditional (certified=False)
    gb = LipschitzGrowthBound(
        P_A1,
        P_TAU,
        [0.0, P_W],
        origin="(A5) of reissig2019symbolic; nominal step by Runge-Kutta, error not bounded",
        certified=False,
    )
    t0 = time.perf_counter()
    A = build_abstraction(
        lambda x, u, w: pendulum_step(x, u, w), Box(P_LO, P_HI), U, _cells(P_LO, P_HI, eta), gb
    )
    # a convex target: a cell lies in D when its four corners do
    target = np.all([in_ellipse(c) for c in _corners(A)], axis=0)
    costs = ddma.cell_costs(
        A, target, _boundary(A, P_LO, P_HI), input_cost=ddma.quadratic_input_cost([1.0])
    )
    C = ddma.optimal_control(A, costs, "entry time, running cost u^2")
    return A, C, time.perf_counter() - t0


def chauffeur(eta, mu, r2, solver="reach"):
    """Sec. VIII-C on cells of width at most ``eta``, input points spaced by ``mu``, target
    x^2 + y^2 < r2: (abstraction, value in seconds per cell, controller, seconds).
    ``solver``: "reach" (ddma.reach_avoid, value = tau x steps) or "optimal" (Algorithm 1
    with cost tau per step)."""
    U = np.round(np.arange(-1.0, 1.0 + 1e-9, mu), 10)[:, None]
    # ||v||_inf <= 0.3: the box [-0.3, 0.3]^2 (the source's balls use the infinity norm)
    gb = LipschitzGrowthBound(C_A1, C_TAU, [C_V, C_V], origin="(A5) of reissig2019symbolic")
    t0 = time.perf_counter()
    A = build_abstraction(
        lambda x, u, w: chauffeur_step(x, u), Box(C_LO, C_HI), U, _cells(C_LO, C_HI, eta), gb
    )
    far = np.max([np.sum(c**2, axis=1) for c in _corners(A)], axis=0)
    target = far < r2  # the disc is convex and centred at 0: the farthest corner decides
    avoid = _boundary(A, C_LO, C_HI)
    if solver == "reach":
        C = ddma.reach_avoid(A, target, avoid)
        value = C.value * C_TAU
    else:
        C = ddma.optimal_control(A, ddma.cell_costs(A, target, avoid, step=C_TAU), "minimum time")
        value = C.value
    return A, value, C, time.perf_counter() - t0


def _input(A, C, x):
    """Input of a controller at x and whether it stops (target reached)."""
    q = int(A.cell_of(np.atleast_2d(x))[0])
    if q < 0 or not C.domain[q]:
        raise AssertionError(f"state {x} left the controller's domain")
    if getattr(C, "stop", None) is not None:
        if C.stop[q]:
            return None
        return A.U.points[C.policy[q]]
    if C.value[q] == 0:
        return None
    return A.U.points[np.flatnonzero(C.allowed[q])[0]]


def simulate_pendulum(A, C, x0, rng, runs=20, max_steps=500):
    """Closed loops from x0 (disturbance held per step, drawn from [-w, w], half of the runs
    at its ends): largest cost, and whether every run reached D without leaving K."""
    worst = 0.0
    for r in range(runs):
        x, cost = np.array(x0, float), 0.0
        for _ in range(max_steps):
            u = _input(A, C, x)
            if u is None:
                assert in_ellipse(x), "stopped outside D"
                break
            w = rng.choice([-P_W, P_W]) if r % 2 else rng.uniform(-P_W, P_W)
            # a finer integrator than the abstraction's, as the "true" system
            x = pendulum_step(x[None], u[None], np.array([[w]]), 4 * P_SUBSTEPS)[0]
            assert np.all(x > P_LO) and np.all(x < P_HI), "left K"
            cost += float(u[0] ** 2)
        else:
            raise AssertionError("no stop within max_steps")
        worst = max(worst, cost)
    return worst


def simulate_chauffeur(A, value, C, r2, rng, n=100, max_steps=1000):
    """Closed loops from n random won states (pedestrian velocity held per step, drawn from
    the box [-0.3, 0.3]^2, a random corner in every other run): number of runs whose capture
    time exceeds the bound (must be 0)."""
    won = np.flatnonzero(np.isfinite(value))
    late = 0
    for r, q in enumerate(rng.choice(won, size=min(n, won.size), replace=False)):
        lo, hi = A.X.cell_boxes(np.array([q]))
        x = rng.uniform(lo[0], hi[0])
        bound = value[q]
        t = 0.0
        for _ in range(max_steps):
            u = _input(A, C, x)
            if u is None:
                assert x @ x < r2, "stopped outside D"
                break
            if r % 2:
                v = rng.choice([-C_V, C_V], size=(1, 2))
            else:
                v = rng.uniform(-C_V, C_V, size=(1, 2))
            x = chauffeur_step(x[None], u, v)[0]
            assert np.all(x > C_LO) and np.all(x < C_HI), "left K"
            t += C_TAU
        else:
            raise AssertionError("no capture within max_steps")
        late += t > bound + 1e-9
    return late


def run_pendulum(grids, rng):
    print("Sec. VIII-B inverted pendulum, entry time, running cost u^2, tau = 0.2")
    line = np.stack([np.linspace(-2 * np.pi + 1e-3, 2 * np.pi - 1e-3, 4001), np.zeros(4001)], 1)
    x0s = np.array([[-np.pi, 0.0], [np.pi, 0.0]])  # Fig. 5's green dot: (-pi, 0)
    curves = {}
    for i in grids:
        A, C, sec = pendulum(*P_GRIDS[i])
        fin = np.isfinite(C.value)
        b = C.cost_bound(line)
        curves[i + 1] = b
        b0 = C.cost_bound(x0s)
        # integration error of the nominal step, estimated (not bounded)
        cl, ch = A.X.cell_boxes(np.arange(0, A.n_states, 97))
        c = (cl + ch) / 2
        u = np.full((c.shape[0], 1), 2.0)
        err = np.abs(
            pendulum_step(c, u, np.zeros((c.shape[0], 1)))
            - pendulum_step(c, u, np.zeros((c.shape[0], 1)), 8 * P_SUBSTEPS)
        ).max()
        rep = P_REPORTED.get(i + 1)
        print(
            f"  grid {i + 1}: eta {P_GRIDS[i][0][0]}, mu {P_GRIDS[i][1]}: {A.n_states} cells x "
            f"{A.n_inputs} inputs, {A.n_transitions()} transitions, {sec:.1f} s"
        )
        print(
            f"    won {fin.mean():.4f} of the cells; bound at the source's initial state (-pi, 0) "
            f"{b0[0]:.2f} (at (pi, 0): {b0[1]:.2f}); line x2 = 0 won on "
            f"{np.isfinite(b).mean():.4f}, largest finite "
            f"bound there: {b[np.isfinite(b)].max():.2f}"
            + (f" (source C{i + 1} at its initial state: {rep})" if rep else "")
            + f"; Runge-Kutta error estimate {err:.1e}"
        )
        worst = simulate_pendulum(A, C, x0s[0], rng)
        print(f"    20 closed loops from (-pi, 0): largest cost {worst:.2f} <= bound {b0[0]:.2f}")
        assert worst <= b0[0] + 1e-9
    return curves


def run_chauffeur(rng, grids=(0, 1, 2, 3)):
    print("Sec. VIII-C homicidal chauffeur, minimum time, tau = 0.1")
    curves = {}
    A, v_opt, C, sec_o = chauffeur(*C_GRIDS[0], C_RADII2[0], "optimal")
    _, v_reach, _, sec_r = chauffeur(*C_GRIDS[0], C_RADII2[0], "reach")
    same = np.array_equal(np.isfinite(v_opt), np.isfinite(v_reach)) and np.allclose(
        v_opt[np.isfinite(v_opt)], v_reach[np.isfinite(v_reach)]
    )
    print(
        f"  grid 1: Algorithm 1 ({sec_o:.1f} s) and reach_avoid x tau ({sec_r:.1f} s) give "
        f"the same values: {same}"
    )
    assert same
    line = np.stack([np.linspace(-4.5, 4.5, 4001), np.zeros(4001)], 1)  # Fig. 6: y = 0
    for r2 in C_RADII2:
        print(f"  target x^2 + y^2 < {r2}")
        for i in grids:
            A, value, C, sec = chauffeur(*C_GRIDS[i], r2)
            fin = np.isfinite(value)
            rep = C_REPORTED.get(i + 1)
            print(
                f"    grid {i + 1}: eta {C_GRIDS[i][0][0]}, mu {C_GRIDS[i][1]}: {A.n_states} "
                f"cells x {A.n_inputs} inputs, {sec:.1f} s; won {fin.mean():.4f} of the "
                f"cells; capture-time bound: largest {value[fin].max():.1f} seconds, median "
                f"{np.median(value[fin & (value > 0)]):.1f} seconds"
            )
            b0 = value[A.cell_of(C_X0)]
            print(
                f"      at the source's initial state (-3, 1): {b0[0]:.1f} seconds (mirror (3, 1): "
                f"{b0[1]:.1f})" + (f"; source C{i + 1}: {rep} seconds" if rep else "")
            )
            if r2 == C_RADII2[0]:
                q = A.cell_of(line)
                curves[i + 1] = np.where(q >= 0, value[np.maximum(q, 0)], np.inf)
            if i == 0:
                late = simulate_chauffeur(A, value, C, r2, rng)
                print(f"      100 closed loops from won states: {late} later than the bound")
                assert late == 0
    return curves


def main(mode="default", plot=True):
    """``mode``: "quick" (pendulum grid 1, chauffeur grids 1-2), "default" (pendulum grids
    1-2, chauffeur grids 1-4) or "full" (adds pendulum grid 3)."""
    rng = np.random.default_rng(0)
    pend = {"quick": (0,), "default": (0, 1), "full": (0, 1, 2)}[mode]
    pc = run_pendulum(pend, rng)
    cc = run_chauffeur(rng, (0, 1) if mode == "quick" else (0, 1, 2, 3))
    if plot:
        _plot(pc, cc)


def _plot(pc, cc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4))
    x1 = np.linspace(-2 * np.pi + 1e-3, 2 * np.pi - 1e-3, 4001)
    for k, v in pc.items():
        a.plot(x1, np.where(np.isfinite(v), v, np.nan), lw=1, label=f"grid {k}")
    for k, r in P_REPORTED.items():
        a.axhline(r, color="k", ls=":", lw=0.8)
        a.annotate(
            f"source C{k}: {r}",
            (0.02, r),
            xycoords=("axes fraction", "data"),
            xytext=(0, 2),
            textcoords="offset points",
            fontsize=7,
        )
    a.set(xlabel="$x_1$ (at $x_2 = 0$)", ylabel="bound on $\\sum u^2$", title="Pendulum")
    a.legend(frameon=False, fontsize=7)
    xs = np.linspace(-4.5, 4.5, 4001)
    for k, v in cc.items():
        b.plot(xs, np.where(np.isfinite(v), v, np.nan), lw=1, label=f"grid {k}")
    for k, r in C_REPORTED.items():
        b.axhline(r, color="k", ls=":", lw=0.8)
        b.annotate(
            f"source C{k}: {r} s",
            (0.02, r),
            xycoords=("axes fraction", "data"),
            xytext=(0, 2),
            textcoords="offset points",
            fontsize=7,
        )
    b.set(
        xlabel="$x$ (at $y = 0$)",
        ylabel="capture-time bound (s)",
        title="Homicidal chauffeur, $x^2 + y^2 < 0.09$ (capture radius 0.3)",
    )
    b.legend(frameon=False, fontsize=7)
    fig.suptitle(
        "ddma's closed-loop bounds (growth-bound grids, Algorithm 1) against the source's "
        "(Reissig and Rungger 2019, Figs. 5-6)",
        fontsize=9,
    )
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "tac2019_reissig_examples.png", dpi=150)
    print("saved tac2019_reissig_examples.png")


if __name__ == "__main__":
    mode = "full" if "--full" in sys.argv else "quick" if "--quick" in sys.argv else "default"
    main(mode, plot="--no-plot" not in sys.argv)
