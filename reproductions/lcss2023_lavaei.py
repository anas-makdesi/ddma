"""Reproduce the case studies of Lavaei and Frazzoli (IEEE L-CSS 7, 2023), Sec. 6: symbolic
models of a DC motor and a jet engine compressor with alternating bisimulation functions (ABF)
from sampled data.

Source: `lavaei2023datadriven`, read in the arXiv version 2206.09397 (v1, the only one); the
journal version was not opened.

What is printed and compared with the source:

1. sample sizes N of (5.1): the printed 156,052 and 1,100,794 come out exactly, but only when
   the sum over the values of gamma~ has two terms; the source's own three values give more;
2. the printed ABFs against the source's conditions (4.2) and relation (3.3): they violate
   phi_2 <= 0 and {V <= rho} is empty, because V >= 0.2 > rho;
3. the best value mu* of the sampled program (4.3), solved with fewer samples and inputs than
   the source, and the bound on mu* that one sample gives for every V of the source's form
   (R-0091, item 6): both stay above the needed -eps_k, close to -rho~/(2 - gamma~);
4. the jet engine's symbolic model: every cell is its own successor under every input;
5. Fig. 1 (DC motor, closed loop) with ddma's checked relation of the same kind, and what the
   relation costs on the jet engine (precision as large as the state set, so Fig. 2 cannot be
   produced with a guarantee);
6. Fig. 3: N as a function of eps_k and beta (the figure's axis ranges are not printed in the
   text; a table over a range around the printed point).

Not reproduced: the printed ABF coefficients and mu*_N (impossible, see 2 and 3), the source's
Lipschitz constants (not all bounds behind them are printed), Fig. 2.

Run: python reproductions/lcss2023_lavaei.py          (about 40 s)
     add --plot to draw Figs. 1 and 3 into reproductions/results/lcss2023_lavaei.png
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from ddma import benchmarks
from ddma.methods.sampled_bisimulation import (
    build_sampled_model,
    check_source_certificate,
    safety_controller,
    source_lipschitz_linear,
    source_lipschitz_nonlinear,
    source_program,
    source_sample_size,
)

GAMMAS = (0.1, 0.2, 0.3)
BETA = 0.01
CASES = {
    "DC motor": {
        "id": "dc_motor_lavaei",
        "eps": 0.013,
        "lipschitz": (1.55, 1.55, 1.55),
        "N": 156052,
        "rho_tilde": 0.015,
        "terms": ((0, 4), (1, 4)),
        "eta": (0.2, 0.01),
        "const": 0.2,
        "mu": -0.014,
        "rho": 0.021,
        "eps_rel": 0.37,
        "starts": ((0.3, -0.3),),
    },
    "jet engine": {
        "id": "jet_engine_lavaei",
        "eps": 0.006,
        "lipschitz": (1.8, 1.9, 2.02),
        "N": 1100794,
        "rho_tilde": 0.01,
        "terms": ((0, 2), (1, 2)),
        "eta": (0.0004, 0.0016),
        "const": 0.2,
        "mu": -0.007,
        "rho": 0.012,
        "eps_rel": 0.35,
        "starts": ((0.1, -0.1),),
    },
}


def input_grid(b, spacing):
    """The source's finite input set: points every ``spacing``, ends included."""
    U = b.sets["U"]
    axes = [np.linspace(a, c, round((c - a) / spacing) + 1) for a, c in zip(U.lo, U.hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))


def stepper(b):
    """``step(X, u)`` for rows of states and one input."""
    return lambda x, u: b.system.step(x, np.tile(np.asarray(u, float), (len(x), 1)))


def symbolic(b, inputs, n):
    """Centres of n x n cells and the cell index of each centre's successor (2.3)."""
    c1 = (np.arange(n) + 0.5) / n - 0.5
    C = np.stack(np.meshgrid(c1, c1, indexing="ij"), -1).reshape(-1, 2)
    step = stepper(b)
    succ = np.empty((len(C), len(inputs)), int)
    for p, u in enumerate(inputs):
        y = step(C, u)
        k = np.clip(np.floor((y + 0.5) * n).astype(int), 0, n - 1)
        ok = np.all(np.abs(y) <= 0.5, axis=1)
        succ[:, p] = np.where(ok, k[:, 0] * n + k[:, 1], -1)
    return C, succ


def sample_sizes():
    print("1. Sample sizes N of (5.1), beta = 0.01")
    for name, s in CASES.items():
        e, L = s["eps"], s["lipschitz"]
        two = L[1:2] * 2  # the value that gives the printed number, used twice
        print(f"  {name}: printed N = {s['N']}")
        print(
            f"    three values of gamma~, r = 4 (as stated): {source_sample_size(e, L, BETA, 2, 4)}"
        )
        print(
            f"    two terms with I = {two[0]}, r = 4:            "
            f"{source_sample_size(e, two, BETA, 2, 4)}"
        )
        print(
            f"    three values, r = 5 (mu counted):          {source_sample_size(e, L, BETA, 2, 5)}"
        )
    # Lemma 5.4 / 5.6 with the printed bounds: coefficients in [-0.2, 0.2], lambda_max <= 0.4
    A = benchmarks.get("dc_motor_lavaei").system.A
    x = math.hypot(0.5, 0.5)
    i_dc = source_lipschitz_linear(
        np.linalg.norm(A, 2), 0.007, x, math.hypot(0.3, 0.3), 0.05, 0.3, 0.0, 0.4
    )
    # the jet engine's step: ||f|| at a corner and ||df/dx|| on X, sampled
    g = np.linspace(-0.5, 0.5, 101)
    X = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    jet = benchmarks.get("jet_engine_lavaei").system
    f_max = max(
        np.linalg.norm(jet.step(X, np.full((len(X), 1), u)), axis=1).max() for u in (-0.5, 0.5)
    )
    J = np.array([[[1 - 0.01 * (3 * a + 1.5 * a * a), -0.01], [0.01, 1.0]] for a in g])
    i_jet = source_lipschitz_nonlinear(
        f_max, np.linalg.norm(J, 2, axis=(1, 2)).max(), x, 0.05, 0.3, 0.0, 0.4
    )
    print(
        "  Lipschitz constants, lambda(P) in [0, 0.4], gamma~ = 0.3: Lemma 5.4 (DC motor) "
        f"{i_dc:.2f}\n    (printed 1.55), Lemma 5.6 (jet engine) {i_jet:.2f} (printed 2.02)"
    )


def certificates(rng):
    print("\n2. The printed ABFs at 400 random states, all cells (28 x 28), all inputs")
    for name, s in CASES.items():
        b = benchmarks.get(s["id"])
        U = input_grid(b, 0.05)
        C, succ = symbolic(b, U, 28)
        x = rng.uniform(-0.5, 0.5, (400, 2))
        step = stepper(b)
        xp = np.stack([step(x, u) for u in U], axis=1)
        sigma = s["rho"] / s["eps_rel"] ** 2
        (_, p1), (_, p2) = s["terms"]
        a1, a2 = s["eta"]
        print(f"  {name}: V = {a1} d1^{p1} + {a2} d2^{p2} + {s['const']}, rho = {s['rho']}")
        for g in GAMMAS:
            r = check_source_certificate(
                x, xp, C, succ, s["terms"], s["eta"], s["const"], sigma, g, s["rho_tilde"], s["rho"]
            )
            print(
                f"    gamma~ = {g}: max phi_1 = {r['phi_1']:.3f}, max phi_2 = {r['phi_2']:.3f} "
                f"(needs <= 0), phi_2 > 0 on {100 * r['violated']:.1f} % of the triples"
            )
        print(
            f"    smallest V = {r['min_V']:.3f}; some pair has V <= rho: "
            f"{'yes' if r['relation_nonempty'] else 'no (the relation is empty)'}"
        )


def best_values(rng):
    print("\n3. Smallest mu* of (4.3): 2,000 samples, 20 x 20 cells, a few inputs, |eta| <= 0.2")
    print("   and the lower bound on mu* from one sample and its own cell, for every such V")
    for name, s in CASES.items():
        b = benchmarks.get(s["id"])
        U = input_grid(b, 0.3 if s["id"].startswith("dc") else 0.5)
        C, succ = symbolic(b, U, 20)
        x = rng.uniform(-0.5, 0.5, (2000, 2))
        step = stepper(b)
        xp = np.stack([step(x, u) for u in U], axis=1)
        out = source_program(x, xp, C, succ, s["terms"], GAMMAS, s["rho_tilde"], 0.2)
        # (2 - gamma~) mu >= -rho~ + V(x+ - c+) - V(x - c), and |eta_j| <= 0.2
        own = np.argmin(np.sum((x[:, None] - C[None]) ** 2, -1), axis=1)
        d, dp = x - C[own], xp[:, 0] - C[succ[own, 0]]
        change = 0.2 * sum(np.abs(dp[:, i] ** p - d[:, i] ** p) for i, p in s["terms"])
        for r in out:
            bound = (-s["rho_tilde"] - change.min()) / (2 - r.gamma)
            print(
                f"  {name}, gamma~ = {r.gamma}: mu* = {r.mu:.5f}, bound from one sample "
                f"{bound:.5f}; needed <= {-s['eps']}, printed {s['mu']}"
            )


def jet_self_loops():
    print("\n4. The jet engine's symbolic model (2.3), all 21 inputs")
    b = benchmarks.get("jet_engine_lavaei")
    U = input_grid(b, 0.05)
    for n, what in ((20, "side 0.05"), (29, "diameter below 0.05")):
        C, succ = symbolic(b, U, n)
        stay = np.mean(succ == np.arange(len(C))[:, None])
        print(f"  {n} x {n} cells ({what}): {100 * stay:.2f} % of the transitions are self-loops")
    x = np.array([[-0.499, 0.499]])
    y = np.vstack([b.system.step(x, u[None]) for u in U])
    print(
        f"  from x = (-0.499, 0.499) every input gives x1+ = {y[:, 0].max():.4f} < -0.5: the state "
        "leaves X,\n  while its cell is safe for ever in the symbolic model under every input"
    )


def ddma_models():
    print(
        "\n5. ddma's relation of the same kind (R-0091): V = d' P d, no constant, margin on samples"
    )
    traj = None
    for name, s in CASES.items():
        b = benchmarks.get(s["id"])
        U = input_grid(b, 0.15 if s["id"].startswith("dc") else 0.25)
        if s["id"].startswith("dc"):
            L_f = float(np.linalg.norm(b.system.A, 2))
        else:
            from ddma.comparison import knowledge
            from ddma.methods.incremental_stability import interval_vertices

            k = knowledge(b)
            L_f = max(np.linalg.norm(v, 2) for v in interval_vertices(k.J_lo[:, :2], k.J_hi[:, :2]))
        for sampling, samples, label in (("grid", 80, "80 x 80 grid"), ("iid", 6400, "6,400 iid")):
            t = time.time()
            m = build_sampled_model(
                stepper(b), b.sets["X"], U, 20, L_f, sampling=sampling, samples=samples,
                rng=np.random.default_rng(0), gammas=(0.05, 0.3, 0.9), p_max=(1.0, 2.0),
            )  # fmt: skip
            c = safety_controller(m, b.sets["X"])
            x = np.random.default_rng(1).uniform(-0.5, 0.5, (20000, 2))
            share = 100 * float(np.mean(c.contains(x)))
            print(
                f"  {name}, {label} samples per input: precision {m.eps:.4f} (printed "
                f"{s['eps_rel']}), confidence {1 - m.beta:g}, {c.n_winning} winning cells, "
                f"{share:.1f} % of X"
            )
            print(f"(timing) {time.time() - t:.1f} s")
            if name == "DC motor" and sampling == "grid":
                traj = closed_loop(b, c, s["starts"][0])
    return traj


def closed_loop(b, c, start, steps=100):
    x, X, V = np.array([start], float), [np.array(start)], []
    for _ in range(steps):
        u = c.safe_input(x)
        x = b.system.step(x, u)
        X.append(x[0].copy())
        V.append(u[0].copy())
    X, V = np.array(X), np.array(V)
    print(
        f"  Fig. 1 (DC motor from {start}, {steps} steps): |x| <= {np.abs(X).max():.3f}, inputs in "
        f"[{V.min():.2f}, {V.max():.2f}], never outside X: {bool(np.all(np.abs(X) <= 0.5))}"
    )
    return X, V


def figure_3():
    print("\n6. Fig. 3 (jet engine): N of (5.1) for three gamma~, r = 4")
    eps, betas = (0.004, 0.006, 0.01, 0.02, 0.05), (1e-1, 1e-2, 1e-4, 1e-8)
    L = CASES["jet engine"]["lipschitz"]
    print("  eps_k:      " + "".join(f"{e:>10g}" for e in eps))
    T = np.array([[source_sample_size(e, L, be, 2, 4) for e in eps] for be in betas])
    for be, row in zip(betas, T):
        print(f"  beta {be:<7g}" + "".join(f"{v:>10d}" for v in row))
    down = np.all(np.diff(T, axis=1) < 0) and np.all(np.diff(T, axis=0) > 0)
    print(f"  decreasing in eps_k and in beta, as in the figure: {bool(down)}")


def draw(traj):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, V = traj
    fig, ax = plt.subplots(1, 3, figsize=(11, 3), constrained_layout=True)
    ax[0].plot(X, lw=1.2, label=["$x_1$", "$x_2$"])
    ax[0].set(title="DC motor, states", xlabel="step", ylim=(-0.5, 0.5))
    ax[1].step(range(len(V)), V, lw=1.2, where="post", label=["$u_1$", "$u_2$"])
    ax[1].set(title="DC motor, inputs", xlabel="step", ylim=(-0.32, 0.32))
    L = CASES["jet engine"]["lipschitz"]
    e, be = np.geomspace(0.004, 0.05, 12), np.geomspace(1e-8, 1e-1, 9)
    T = [[source_sample_size(a, L, b, 2, 4) for a in e] for b in be]
    c = ax[2].pcolormesh(e, be, np.log10(T), shading="gouraud")
    ax[2].set(title="jet engine, $\\log_{10} N$ of (5.1)", xlabel="$\\varepsilon_k$",
              ylabel="$\\beta$", xscale="log", yscale="log")  # fmt: skip
    ax[2].set_xticks([0.004, 0.01, 0.05], ["0.004", "0.01", "0.05"])
    ax[2].xaxis.set_minor_formatter("")
    fig.colorbar(c, ax=ax[2])
    for a in ax[:2]:
        a.legend(fontsize=8)
    out = Path(__file__).resolve().parent / "results" / "lcss2023_lavaei.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    rng = np.random.default_rng(0)
    sample_sizes()
    certificates(rng)
    best_values(rng)
    jet_self_loops()
    traj = ddma_models()
    figure_3()
    if args.plot:
        draw(traj)


if __name__ == "__main__":
    main()
