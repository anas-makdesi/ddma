"""Zamani and Arcak, "Compositional abstraction for networks of control systems: a dissipativity
approach", IEEE TCNS 5(3), 1003-1015, 2018 (read in arXiv 1608.01590v2), Section 6,
recomputed with ``ddma.methods.compositional``.

1. **Storage functions (Sec. 6).** For each subsystem Sigma_i = (0, I_3, C_1i, I_3, I_3) the
   paper's choice Mhat_i = I, K_i = -lambda I, kappa_i = 2 lambda, Z_i = W_i = I, L_1i = 0,
   X^11 = X^22 = 0, X^12 = X^21 = I, P_i = 1, H_i = 1, W_hat_i = 1 passes Assumption 1 and
   (5.8) (Thm. 5.5), with R_i = 1 from (5.15), so rho_ext = 0, eta(s) = 2 lambda s (the
   paper prints eta(r) = -2 lambda r: sign misprint, literature-errata 84) and
   alpha_i(r) = r^2 / lambda_max(C_1i^T C_1i) = r^2.
2. **Composition (Thm. 4.2, (6.3)).** The abstract coupling from (4.2) for the complete graph
   on 9 nodes in groups of three is M_hat = [[-6, 3, 3], [3, -6, 3], [3, 3, -6]] (an equitable
   partition), and (4.1) reduces to -L - L^T <= 0 with mu = 1. ddma checks (4.1) for complete
   graphs of 9, 90 and 900 nodes (groups of three): it holds at every size (the scale-free
   claim), while the small-gain quantity of Remark 6.1, (n - 1)/(n - 1 + lambda), tends to 1.
3. **Output error.** With x(0) = P x_hat(0) (V = 0) and rho_ext = 0 the paper concludes
   ||zeta(t) - zeta_hat(t)|| = 0 for all t. ddma's bound gives 0 and a joint run through the
   interface (continuous feedback, numerical integration) stays at rounding level; from a
   mismatched start the bound sqrt(max_i 1/(mu_i a_i) e^{-2 lambda t} V(0)) holds along the run.
4. **Fig. 3 (closed loop).** The paper's SCOTS controller and sampling period are not printed.
   ddma solves the two reach-avoid games T1 -> T2 and T2 -> T1 inside S avoiding O_1..O_5
   (sets of Fig. 3) on a grid of the 3-dimensional abstraction (Reissig et al. 2017 growth
   bound; tau = 0.05, abstract inputs {-14, 0, 14}^3, i.e. inside the paper's [-14, 14]^3),
   alternates them (two laps of the "visit T1 and T2 infinitely often" part of (6.4)) and
   runs the 9-dimensional network through the interface. Reported: winning cells, laps
   completed, obstacle hits of the output, largest output error.

Run: ``python reproductions/tcns2018_zamani.py [--plot FILE]``.
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.benchmarks import consensus_network as cn
from ddma.methods.compositional import (
    LinearSubsystem,
    abstract_subsystem,
    compose,
    simulate,
    storage_function,
)

LAMBDA = 1.0
TAU = cn.TAU
U_HAT = 14.0
CELLS = 50  # cells of width 0.2 on S = [0, 10]^3


def section6_pairs(n_nodes=9, group=3, lam=LAMBDA):
    """The storage functions of Section 6 for the complete graph on ``n_nodes`` nodes split
    into groups of ``group`` (output: the first state of each group in the paper's
    9-node example, i.e. C_1i selects state i of group i; for larger graphs the first
    state)."""
    pairs = []
    for i in range(n_nodes // group):
        C1 = np.zeros((1, group))
        C1[0, i if n_nodes == 9 else 0] = 1.0
        s = LinearSubsystem(np.zeros((group, group)), np.eye(group), C1, np.eye(group),
                            np.eye(group))  # fmt: skip
        one = np.ones((group, 1))
        a, Q = abstract_subsystem(s, one, H=one, Z=np.eye(group), W_hat=one, B_hat=np.eye(1))
        f = storage_function(
            s, a, one, Mhat=np.eye(group), K=-lam * np.eye(group), kappa=2 * lam,
            Z=np.eye(group), W=np.eye(group), W_hat=one, H=one,
            X11=np.zeros((group, group)), X12=np.eye(group), X22=np.zeros((group, group)), Q=Q,
        )  # fmt: skip
        pairs.append(f)
    return pairs


def item1():
    pairs = section6_pairs()
    f = pairs[0]
    worst = max(max(p.residuals.values()) for p in pairs)
    print(
        f"Sec. 6 storage functions (lambda = {LAMBDA:g}): Assumption 1 and (5.8) hold for all 3 "
        f"subsystems (relative residuals below 1e-12: {worst < 1e-12}; (5.5) largest relative "
        f"eigenvalue <= 1e-12: {max(p.margin for p in pairs) <= 1e-12})"
    )
    print(
        f"  R_i from (5.15) = {np.round(f.interface.R.ravel(), 12).tolist()} (paper: 1); "
        f"eta(s) = {f.rate:g}*s (paper prints -2 lambda r); rho_ext coefficient "
        f"{f.input_coeff:g} (paper: 0); alpha_i(r) = {f.alpha_coeff:g} r^2 (paper: "
        "r^2 / lambda_max(C_1i^T C_1i) = r^2)"
    )
    return pairs


def item2(pairs):
    net = compose(pairs, -cn.laplacian())
    print(
        f"Composition (Thm. 4.2): M_hat from (4.2) = {np.round(net.coupling_hat, 12).tolist()} "
        f"(paper (6.3): equitable partition); (4.1) with mu = 1: largest relative eigenvalue "
        f"<= 1e-12: {net.margin <= 1e-12}"
    )
    for n in (9, 90, 900):
        p = section6_pairs(n, 3)
        net_n = compose(p, -cn.laplacian(n))
        sg = (n - 1) / (n - 1 + LAMBDA)
        print(
            f"  complete graph, n = {n:3d} ({n // 3} groups): (4.1) holds (relative eigenvalue "
            f"<= 1e-12: {net_n.margin <= 1e-12}); small-gain quantity of Remark 6.1 "
            f"(n-1)/(n-1+lambda) = {sg:.4f}"
        )
    return net


def item3(net):
    x_hat0 = np.array([1.5, 1.5, 1.5])
    x0 = np.repeat(x_hat0, 3)
    run = simulate(net, x0, x_hat0, lambda t, z: U_HAT * np.array([np.sin(t), np.cos(t), -1.0]),
                   2.0, n_eval=401)  # fmt: skip
    err = np.max(np.linalg.norm(run["y"] - run["y_hat"], axis=1))
    print(
        f"Output error from x(0) = P x_hat(0): bound {net.output_bound(U_HAT * np.sqrt(3)):g} "
        f"(paper: 0); largest ||zeta - zeta_hat|| in a joint run until t = 2 "
        f"below 1e-9: {err < 1e-9}"
    )
    x0b = x0 + np.array([0.3, -0.2, 0.1, 0.0, 0.2, -0.1, -0.3, 0.1, 0.2])
    v0 = net.value(x0b, x_hat0)
    run = simulate(net, x0b, x_hat0, lambda t, z: U_HAT * np.array([np.sin(t), 1.0, -1.0]),
                   2.0, n_eval=401)  # fmt: skip
    err = np.linalg.norm(run["y"] - run["y_hat"], axis=1)
    bound = np.array([net.output_bound(0.0, v0, t) for t in run["t"]])
    print(
        f"  mismatched start, V(0) = {v0:.3f}: ||zeta - zeta_hat|| <= sqrt(e^(-2 lambda t) V(0)) "
        f"along the run: {bool(np.all(err <= bound + 1e-9))} (at t = 2: {err[-1]:.3f} <= "
        f"{bound[-1]:.3f})"
    )


def _games(net):
    from ddma.benchmarks.arch_linear import zoh
    from ddma.core import Box
    from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction, lipschitz_matrix
    from ddma.synthesis.controllers import reach_avoid

    Ah, Bh = zoh(net.abstract.A, net.abstract.B, TAU)
    S = Box(*cn.S)

    def step(z, v, w):
        return z @ Ah.T + v @ Bh.T

    ax = np.array([-U_HAT, 0.0, U_HAT])
    pts = np.array(np.meshgrid(ax, ax, ax, indexing="ij")).reshape(3, -1).T
    L = lipschitz_matrix(net.abstract.A, net.abstract.A)
    abst = build_abstraction(step, S, pts, [CELLS] * 3, LipschitzGrowthBound(L, TAU))
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    avoid = np.zeros(abst.n_states, bool)
    for olo, ohi in cn.OBSTACLES:
        avoid |= np.all((lo <= np.array(ohi)) & (hi >= np.array(olo)), axis=1)
    ctrls = []
    for tlo, thi in (cn.T2, cn.T1):
        target = np.all((lo >= np.array(tlo)) & (hi <= np.array(thi)), axis=1) & ~avoid
        ctrls.append(reach_avoid(abst, target, avoid))
    return abst, ctrls, Ah, Bh


def item4(net, plot=None):
    from ddma.benchmarks.arch_linear import zoh
    from ddma.core import Box

    abst, (to_t2, to_t1), Ah, Bh = _games(net)
    print(
        f"Fig. 3: grid of the abstraction {abst.n_states} cells x {abst.n_inputs} inputs, "
        f"tau = {TAU:g}; winning cells T1 -> T2: {int(to_t2.domain.sum())}, T2 -> T1: "
        f"{int(to_t1.domain.sum())}"
    )
    c, itf = net.concrete, net.interface
    # joint system of the network through the interface (applied continuously) and the
    # abstraction, input v held over a period: linear, so sampled exactly (zero-order hold)
    n, r = c.A.shape[0], net.abstract.A.shape[0]
    Aj = np.block([[c.A + c.B @ itf.K, c.B @ (itf.Q - itf.K @ itf.P)],
                   [np.zeros((r, n)), net.abstract.A]])  # fmt: skip
    Bj = np.vstack([c.B @ itf.R, net.abstract.B])
    Ajd, Bjd = zoh(Aj, Bj, TAU)
    T1, T2 = Box(*cn.T1), Box(*cn.T2)
    obst = [Box(lo, hi) for lo, hi in cn.OBSTACLES]
    z = np.array([1.5, 1.5, 1.5])
    x = np.repeat(z, 3)
    goal, laps, hits, err, steps = 0, 0.0, 0, 0.0, 0
    Y = [c.C @ x]
    for _ in range(4000):
        ctrl = (to_t2, to_t1)[goal]
        v = ctrl(z)
        if v is None:
            break
        s = Ajd @ np.concatenate([x, z]) + Bjd @ v
        x, z = s[:n], s[n:]
        y = c.C @ x
        Y.append(y)
        err = max(err, float(np.linalg.norm(y - z)))
        hits += int(any(o.contains(y[None])[0] for o in obst))
        steps += 1
        if (T2 if goal == 0 else T1).contains(z[None])[0]:
            laps += 0.5
            goal = 1 - goal
            if laps >= 2:
                break
    print(
        f"  closed loop of the 9-state network through the interface (applied continuously, "
        f"exact sampling of the joint linear system): {laps:g} laps (T1 -> T2 -> T1) in "
        f"{steps} steps, obstacle hits of the output {hits}, largest "
        f"||zeta - zeta_hat|| at the samples below 1e-9: {err < 1e-9} (paper: 0)"
    )
    if plot:
        _plot(np.array(Y), plot)


def _plot(Y, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot(Y[:, 0], Y[:, 1], Y[:, 2], lw=1)
    for lo, hi in cn.OBSTACLES:
        ax.bar3d(lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], alpha=0.15,
                 color="tab:blue")  # fmt: skip
    for lo, _hi in (cn.T1, cn.T2):
        ax.bar3d(lo[0], lo[1], lo[2], 1, 1, 1, alpha=0.3, color="tab:red")
    ax.set(xlim=(0, 10), ylim=(0, 10), zlim=(0, 10), xlabel="y1", ylabel="y2", zlabel="y3")
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main(argv):
    plot = argv[argv.index("--plot") + 1] if "--plot" in argv else None
    pairs = item1()
    net = item2(pairs)
    item3(net)
    item4(net, plot)


if __name__ == "__main__":
    main(sys.argv[1:])
