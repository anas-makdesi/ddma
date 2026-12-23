"""Reproduce the case study of Lavaei, Soudjani, Frazzoli and Zamani (IEEE L-CSS 7, 2023),
Sec. 7: finite Markov decision processes of a jet engine compressor from data, with a stochastic
bisimulation function (SBF).

Source: `lavaei2023constructing`, read in the arXiv version 2206.14402 (v1, the only one); the
journal version was not opened.

What is printed and compared with the source:

1. sample sizes: N = 553,559 of (5.1) and M = 783 of Lemma 4.2, the Lipschitz constant 9.39;
2. the sampled program (4.3b) with fewer samples and cells: a *constant* function reaches
   -0.042, better than the printed -0.041, so the program accepts functions that carry no
   information about the system;
3. the printed function in Theorem 3.4: the bound on the probability of a gap is above 1 for
   every admissible alpha, and for every function with the printed psi and coefficient bounds;
4. the two finite models, from estimated and from exact means and standard deviations, and Fig. 2
   (10 noise realisations, 5 steps);
5. the guarantee that ddma proves for the same system from data (R-0129), and simulated runs.

Not reproduced: the printed function as a proof of "gap at most 0.7 with probability 90 %"
(see 3), the Lipschitz constant 9.39 (Lemma 9.2 gives another number, see 1), the program at the
source's size (553,559 samples with 783 noise values each; see 2 for why the size does not
matter), AMYTISS (ddma's own solver is used).

Run: python reproductions/lcss2023_lavaei_random.py          (about 50 s)
     add --plot to draw Fig. 2 into reproductions/results/lcss2023_lavaei_random.png
"""

from __future__ import annotations

import argparse
import itertools
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from ddma import benchmarks
from ddma.methods.sampled_bisimulation import source_lipschitz_nonlinear, source_sample_size
from ddma.methods.sampled_random_bisimulation import (
    centred_jacobian,
    fit_random_model,
    gaussian_markov_model,
    repeatable_step,
    source_gap_bound,
    source_noise_samples,
    source_transition_samples,
)

B = benchmarks.get("jet_engine_random_lavaei")
X, START, T = B.sets["X"], np.array([-0.3, 0.3]), 5
INPUTS = np.linspace(-0.5, 0.5, 21)[:, None]
PSI, Q3, MU = 0.047, 16.0, 0.005
# d f / d x over X: 1 - 0.01 (3 x1 + 1.5 x1^2) in [0.98125, 1.01125]
J_LO, J_HI = [[0.98125, -0.01], [0.01, 1.0]], [[1.01125, -0.01], [0.01, 1.0]]


def grid(n):
    c = (np.arange(n) + 0.5) / n - 0.5
    return np.stack(np.meshgrid(c, c, indexing="ij"), -1).reshape(-1, 2)


def cell(x, n):
    """Cell index of rows of x, -1 outside X."""
    k = np.clip(np.floor((x + 0.5) * n).astype(int), 0, n - 1)
    return np.where(np.all(np.abs(x) <= 0.5, axis=-1), k[..., 0] * n + k[..., 1], -1)


def step(x, u, noise):
    return B.system.step(x, np.broadcast_to(u, (len(x), 1)), noise=noise)


def sample_sizes():
    print("1. Sample sizes and constants, beta_1 = beta_2 = 0.01")
    e2 = (0.04 / 9.39) ** 2
    print(f"  eps_2 = (0.04 / 9.39)^2 = {e2:.3e} (printed 1.81e-05)")
    for c, what in ((4, "alpha, q1, q2, q3, as stated"), (5, "the optimal value counted too")):
        print(f"  N, c = {c} ({what}): {source_sample_size(0.04, 9.39, 0.01, 2, c)}")
    print("    printed 553559")
    q = 783 * 0.01 * MU**2
    print(
        f"  M = {source_noise_samples(q, 0.01, MU)} (printed 783) belongs to a variance bound "
        f"Q = {q:.3e}, which is not printed"
    )
    # |f| is largest at a corner of X: x2+ is affine, x1+ increasing in x1 and decreasing in x2
    corners = np.array(list(itertools.product((-0.5, 0.5), repeat=2)))
    f_max = max(np.linalg.norm(step(corners, u, np.zeros((4, 2))), axis=1).max()
                for u in (-0.5, 0.5))  # fmt: skip
    g = np.linspace(-0.5, 0.5, 101)
    J = np.array([[[1 - 0.01 * (3 * a + 1.5 * a * a), -0.01], [0.01, 1.0]] for a in g])
    L2 = source_lipschitz_nonlinear(
        f_max, np.linalg.norm(J, 2, axis=(1, 2)).max(), math.hypot(0.5, 0.5), 0.05, 1.0, 0.0, 0.02
    )
    print(f"  Lemma 9.2 with lambda_max(P) <= 0.02: L = {L2:.3f} (printed 9.39)")
    print(
        f"  Lemma 6.1, one transition probability within 0.01, confidence 0.99: "
        f"{source_transition_samples(0.01, 0.01)} runs per cell and input"
    )


def sampled_program(rng):
    print("\n2. The program (4.3b): 1,000 samples, 20 x 20 cells, 3 inputs, 200 noise values")
    n, m, M = 20, 1000, 200
    C, x, noise = grid(n), rng.uniform(-0.5, 0.5, (m, 2)), B.system.law.sample(rng, M)
    zero = np.zeros((1, 2))
    d2 = (x[:, None] - C[None]) ** 2  # squares per axis
    rows = []
    for u in (-0.5, 0.0, 0.5):
        fx, fc = step(x, u, zero), step(C, u, zero)
        y = fc[:, None] + noise[None]  # the source maps X to X, so clip the few leaving values
        hat = C[cell(np.clip(y, -0.5, 0.5), n)]
        a = noise[None] - hat  # f(x) + a is the next difference
        m1, m2 = a.mean(1), (a**2).mean(1)
        e = fx[:, None] ** 2 + 2 * fx[:, None] * m1[None] + m2[None]
        rows.append((e - d2).reshape(-1, 2))
    G = np.vstack(rows)
    # q3 cancels in the second condition and makes the first one hold, so q1, q2 and the value
    # remain; the rows with the largest entries decide, checked on all rows below
    keep = np.unique(np.concatenate([np.argsort(G @ w)[-200:] for w in
                                     itertools.product((-1, 0, 1), repeat=2)]))  # fmt: skip
    r = linprog(
        [0, 0, 1], np.column_stack([G[keep], -np.ones(len(keep))]), np.full(len(keep), PSI - MU),
        bounds=[(-0.01, 0.01), (-0.01, 0.01), (None, None)],
    )  # fmt: skip
    best = float((G @ r.x[:2]).max()) - PSI + MU
    printed = float((G @ [0.01, 0.01]).max()) - PSI + MU
    print(f"  best value over |q1|, |q2| <= 0.01:       {best:.4f}")
    print(f"  the printed coefficients 0.01, 0.01:      {printed:.4f} (printed value -0.041)")
    print(f"  the constant function (q1 = q2 = 0):      {MU - PSI:.4f}, for every system")
    print(
        "  and without data: the quadratic part is at most 0.01 (1 + 1) = 0.02 < psi = 0.047 on X,"
        "\n  so (3.2) holds for the printed function whatever the system does inside X"
    )


def printed_guarantee():
    print("\n3. Theorem 3.4 with the printed function, gap 0.7, 5 steps")
    for n in (20, 29):
        far = 2 * (1 - 0.5 / n) ** 2  # the largest |x - c|^2, x in a corner
        alpha = 0.01 + Q3 / far
        d2 = float(np.min(np.sum((START - grid(n)) ** 2, 1)))
        p = source_gap_bound(0.01 * d2 + Q3, PSI, alpha, 0.7, T)
        print(f"  {n} x {n} cells: (3.1) needs alpha <= {alpha:.2f}; the bound is then {p:.2f}")
    print(f"  a bound of 0.1 needs alpha = {(Q3 + PSI * T) / (0.1 * 0.49):.0f}")
    far = 2 * 0.975**2
    low = min(source_gap_bound(q, PSI, 0.01 + q / far, 0.7, T) for q in np.geomspace(1e-6, 1e6, 99))
    print(
        f"  smallest bound over all q3 >= 0, |q1|, |q2| <= 0.01, same psi, 20 x 20 cells: {low:.2f}"
    )
    print("  no state keeps the distance 0.7 from all states outside X (at most 0.5): with this")
    print("  gap the smaller safe set in (3.3) is empty, whatever the probability is")


def figure_2(rng):
    print("\n4. The two finite models (29 x 29 cells of diameter below 0.05, 21 inputs) and Fig. 2")
    n = 29
    C, zero = grid(n), np.zeros((n * n, 2))
    mean = np.stack([step(C, u, zero) for u in INPUTS], 1)
    N = 10**5
    # mean and standard deviation of N samples of the noise, drawn from their exact laws
    m_hat = mean + 0.01 * rng.standard_normal(mean.shape) / math.sqrt(N)
    s_hat = 0.01 * np.sqrt(rng.chisquare(N - 1, mean.shape) / (N - 1))
    res = {}
    for name, a, s in (("data", m_hat, s_hat), ("model", mean, np.full_like(mean, 0.01))):
        P = gaussian_markov_model(a, s, X, n)
        res[name] = P.safety_probability(np.r_[np.ones(n * n, bool), False], T)
    v, w = (np.asarray(res[k].lower)[:-1] for k in ("data", "model"))
    q = int(cell(START[None], n)[0])
    print(
        f"  P(safe for 5 steps) from (-0.3, 0.3): {v[q]:.6f} from data, {w[q]:.6f} from the model"
    )
    print(f"  largest difference over all cells: {np.abs(v - w).max():.4f}")
    same = np.mean(res["data"].policy[:, :-1] == res["model"].policy[:, :-1])
    print(f"  the two controllers choose the same input in {100 * same:.0f} % of the cells")
    noise = B.system.law.sample(rng, 10 * T).reshape(10, T, 2)
    runs = {}
    for k, r in res.items():
        x = [np.tile(START, (10, 1))]
        for t in range(T):
            p = r.policy[t, cell(x[-1], n)]
            x.append(B.system.step(x[-1], INPUTS[p], noise=noise[:, t]))
        runs[k] = np.stack(x, 1)
    a = runs["data"]
    gap = np.linalg.norm(a - runs["model"], axis=-1)
    print(f"  Fig. 2 (top): 10 runs, x1 in [{a[..., 0].min():.2f}, {a[..., 0].max():.2f}], x2 in "
          f"[{a[..., 1].min():.2f}, {a[..., 1].max():.2f}], all in X: "
          f"{bool(np.all(np.abs(a) <= 0.5))}")  # fmt: skip
    print("    (figure: x1 in about [-0.38, -0.28], x2 in [0.28, 0.34])")
    print(f"  Fig. 2 (bottom): largest distance per step: {np.round(gap.max(0), 3)}")
    # the largest distance that any two input sequences can reach in 5 steps
    lo = hi = START[None]
    far = []
    for _ in range(T):
        lo, hi = step(lo, -0.5, np.zeros((1, 2))), step(hi, 0.5, np.zeros((1, 2)))
        far.append(np.linalg.norm(lo - hi))
    print(f"    all inputs -0.5 against all inputs 0.5, no noise: {np.round(far, 3)}")
    print("    (figure: up to about 0.04). Inputs hardly matter in 5 steps, so a small distance")
    print("    does not show that the two models are close")
    return runs


def ddma_guarantee():
    print("\n5. ddma: S = d' P d without a constant, noise added, confidence 0.99, 3 inputs")
    A, L_e = centred_jacobian(J_LO, J_HI)
    print("   cells     gap    runs  P(gap reached)  P(safe) from (-0.3, 0.3)  model alone")
    models = {}
    for n, eps in ((28, 0.2), (40, 0.15), (60, 0.1)):
        t = time.time()
        sim = repeatable_step(B.system, np.random.default_rng(0), 20_001)
        m = fit_random_model(sim, X, [[-0.5], [0.0], [0.5]], n, eps, T, A=A, L_e=L_e)
        c = m.control(X, T)
        q = int(m.cell(START)[0])
        print(f"  {n} x {n}  {eps:5.2f}  {m.runs:6d}  {float(m.gap(m.worst_start(), T)):14.3f}"
              f"  {c.probability(START)[0]:24.3f}  {c.result.lower[q]:11.3f}")  # fmt: skip
        print(f"(timing) {time.time() - t:.1f} s")
        models[n] = m, c
    sim = repeatable_step(B.system, np.random.default_rng(0), 20_001)
    m = fit_random_model(sim, X, INPUTS, 29, 0.7, T, A=A, L_e=L_e)
    print(f"  the source's setting (gap 0.7, 29 x 29 cells, 21 inputs, {m.runs} runs): gap reached "
          f"with probability at most {float(m.gap(m.worst_start(), T)):.4f}")  # fmt: skip
    m, c = models[60]
    print(
        "  gap of 0.1 over longer runs, 60 x 60 cells: "
        + ", ".join(f"{float(m.gap(m.worst_start(), k)):.3f} ({k} steps)" for k in (5, 10, 20))
    )
    rng, twin = np.random.default_rng(1), repeatable_step(B.system, np.random.default_rng(2), 1)
    good, gaps = 0, []
    for _ in range(300):
        x, _, q = c.run(START, lambda s, u: B.system.sample_step(rng, s, u[None]), twin)
        good += len(x) == T + 1 and bool(np.all(np.abs(x) <= 0.5))
        gaps.append(np.linalg.norm(x[q >= 0] - m.points[q[q >= 0]], axis=1).max())
    print(f"  300 simulated runs: {good} stay in X, largest gap {max(gaps):.3f}")


def draw(runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(11, 3), constrained_layout=True)
    a = runs["data"]
    ax[0].plot(a[..., 0].T, "C0", lw=1)
    ax[0].set(title="$x_1$, controller from data", xlabel="step")
    ax[1].plot(a[..., 1].T, "C1", lw=1)
    ax[1].set(title="$x_2$, controller from data", xlabel="step")
    ax[2].plot(np.linalg.norm(a - runs["model"], axis=-1).T, "C2", lw=1)
    ax[2].set(title="distance to the runs with the exact model", xlabel="step")
    out = Path(__file__).resolve().parent / "results" / "lcss2023_lavaei_random.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    rng = np.random.default_rng(0)
    sample_sizes()
    sampled_program(rng)
    printed_guarantee()
    runs = figure_2(rng)
    ddma_guarantee()
    if args.plot:
        draw(runs)


if __name__ == "__main__":
    main()
