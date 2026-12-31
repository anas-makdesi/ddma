"""Kazemi, Majumdar, Salamati, Soudjani, Wooding, NAHS 52 (2024): scenario growth bounds (M2.3).

Read in the arXiv version 2206.08069 (the journal version could not be opened from here).

Reproduced here:
1. Figs. 11 and 12: samples per (cell, input) N against beta and against the violation level
   (the paper's epsilon, ddma's zeta), path-planning case study. The curves match Eq. (6)
   exactly when q is the dimension of the sample space (3 without, 6 with disturbance) and
   beta is not split over the pairs. Thm. 1 needs q = n^2 + n = 12 (decision variables), and
   Alg. 1 splits beta over the pairs; both values are printed.
2. Fig. 13: the margin gamma of Eq. (13) against zeta, L_phi = 1.46. The curve without
   disturbance matches eta_x = 0.025 in every coordinate (inferred; not stated). The curve
   with disturbance has the exponent 1/6 of Eq. (13) but its eta_x, w_bar are not identified.
3. Tables I-III, column N, from Eq. (6) under several readings; only the DC-DC values are
   matched (q = 2n and beta / |Q|, |P| ignored). Path planning and the power refinement use
   the Sec. V method, which Eq. (6) does not describe.
4. DC-DC boost converter (Sec. VI-A, ddma benchmark dcdc_boost, tau = 0.5 assumed from
   SCOTS): on a patch of the paper's grid (eta_x = 0.005), the reach radius of the paper's
   variant and of the corrected one against the exact reach radius of this linear system,
   and the Lipschitz constant L_phi from the model and from Alg. 2 (paper: 0.9935, which
   equals the largest spectral norm of exp(A_p tau), a constant in x alone).

Not re-run: controller synthesis (SCOTS) and the winning-domain sizes |V|, runtimes, the
abstraction refinement of Sec. V, the power-system study, the PAC comparison (Table IV).

Run:  python reproductions/nahs2024_kazemi.py
"""

import numpy as np
from common import save
from scipy.linalg import expm

from ddma.benchmarks.dcdc_boost import A1, A2, B
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.scenario_growth import (
    FlowLipschitz,
    build_scenario_abstraction,
    estimate_flow_lipschitz,
    scenario_margin,
    scenario_sample_size,
)

# Figs. 11-13, read off the published plots (approximate)
FIG11_READ = {"without": {0.01: 840, 0.2: 428}, "with": {0.01: 1305, 0.2: 790}}
FIG13_READ = {0.01: 0.031, 0.2: 0.085}
TABLES = {
    # name: (N in the table, n, |Q|, |P|, non-zero disturbance components, method section).
    # Path planning and the power refinement use the Sec. V method (pairwise samples), so
    # Eq. (6) is not expected to give their N; they are listed for completeness.
    "DC-DC, w = 0": (1807, 2, 40_000, 2, 0, "IV"),
    "DC-DC, w_bar = (0.01, 0)": (2285, 2, 40_000, 2, 1, "IV"),
    "path planning, w = 0": (3127, 3, 88_500, 24, 0, "V"),
    "path planning, w_bar = (0.01, 0, 0)": (4277, 3, 88_500, 24, 1, "V"),
    "power, fixed grid": (3290, 3, 228_480, 20, 2, "IV"),
    "power, refinement": (4460, 3, 228_480, 20, 2, "V"),
}
TAU = 0.5
L_PAPER_DCDC = 0.9935


def dcdc_flow(mode):
    """Exact sampled flow x' = P x + G (b + w) of mode 1 or 2 (constant w over tau)."""
    Am = A1 if mode == 1 else A2
    M = expm(np.block([[Am, np.eye(2)], [np.zeros((2, 4))]]) * TAU)
    return M[:2, :2], M[:2, 2:]


def dcdc_simulate(x, u, w):
    P, G = dcdc_flow(int(u[0]))
    return x @ P.T + (w + B) @ G.T


def main():
    out = {}
    betas, zetas = [0.01, 0.05, 0.1, 0.15, 0.2], [0.01, 0.02, 0.05, 0.1, 0.2]

    print("1. Figs. 11-12 (path planning): N from Eq. (6)")
    fig = {}
    for label, q_fig in (("without", 3), ("with", 6)):
        n11 = {b: scenario_sample_size(0.01, b, q_fig) for b in betas}
        n12 = {z: scenario_sample_size(z, 0.01, q_fig) for z in zetas}
        fig[label] = {"fig11": n11, "fig12": n12}
        print(f"  {label:7s} disturbance, q = {q_fig}: N(beta) = {list(n11.values())}")
        print(f"  {'':7s}              N(zeta) = {list(n12.values())}")
        print(f"  {'':7s}  read off Fig. 11: {FIG11_READ[label]}")
    n_thm = scenario_sample_size(0.01, 0.01, 12)
    n_alg = scenario_sample_size(0.01, 0.01 / (88_500 * 24), 12)
    print(f"  Thm. 1 (q = n^2 + n = 12): N = {n_thm}; with beta split over 88,500 x 24 pairs "
          f"(Alg. 1): N = {n_alg}")  # fmt: skip
    out["figs11_12"] = fig
    out["figs11_12_thm1"] = {"q12": n_thm, "q12_split": n_alg}

    print("2. Fig. 13: gamma = 4 L_phi (zeta prod eta_x)^(1/3), L_phi = 1.46, eta_x = 0.025")
    eta = np.full(3, 0.025)  # inferred from the curve; Eq. (13) multiplies the eta_x(i)
    g13 = {z: scenario_margin(1.46, z, eta, [0, 0, 0], "paper") for z in zetas}
    for z, g in g13.items():
        read = FIG13_READ.get(z)
        print(f"  zeta = {z:4.2f}  gamma = {g:.4f}" + (f"   (read off: {read})" if read else ""))
    out["fig13_without"] = g13

    print("3. Column N of Tables I-III from Eq. (6), zeta = 0.01, beta = 0.01")
    tab = {}
    for name, (n_tab, n, nq, npp, nw, sec) in TABLES.items():
        q_2n = 2 * n if nw else n  # the paper's "2n" (Thm. 3) when there is a disturbance
        cand = {
            "q=n or 2n, beta/|Q|": scenario_sample_size(0.01, 0.01 / nq, q_2n),
            "q=n or 2n, beta/(|Q||P|)": scenario_sample_size(0.01, 0.01 / (nq * npp), q_2n),
            "q=n+n_w (Remark 4), beta/(|Q||P|)": scenario_sample_size(
                0.01, 0.01 / (nq * npp), n + nw
            ),
            "Thm.1+Alg.1: q=n^2+n, beta/(|Q||P|)": scenario_sample_size(
                0.01, 0.01 / (nq * npp), n * n + n
            ),
        }
        tab[name] = {"table": n_tab, "section": sec, **cand}
        name = f"{name} [Sec. {sec}]"
        cols = "   ".join(f"{k}: {v}" for k, v in cand.items())
        print(f"  {name:46s} table {n_tab:5d}   {cols}")
    out["tables"] = tab

    print("4. DC-DC (eta_x = 0.005, zeta = 0.01, beta = 0.01 over the full 40,000 x 2 grid)")
    Ls = []
    for mode in (1, 2):
        P, G = dcdc_flow(mode)
        Ls.append(float(np.abs(np.hstack([P, G])).sum(1).max()))
    L_model = max(Ls)
    # the paper's 0.9935 equals the largest spectral norm of P over the modes: a constant
    # in x only and in the Euclidean norm, not in (x, w) and the infinity norm of Eq. (15)
    L_2x = max(float(np.linalg.norm(dcdc_flow(m)[0], 2)) for m in (1, 2))
    est = estimate_flow_lipschitz(
        dcdc_simulate, [0.65, 4.95], [1.65, 5.95], [0.01, 0.0], [2.0], delta=0.01,
        n=200, m=50, rng=np.random.default_rng(0),
    )  # fmt: skip
    print(f"  L_phi: model {L_model:.4f} (max over modes of ||[P G]||_inf), Alg. 2 estimate "
          f"{est.L:.2f} (mode 2), paper {L_PAPER_DCDC}; max_p ||P_p||_2 = {L_2x:.5f}")  # fmt: skip
    out["dcdc_lipschitz"] = {
        "model": L_model, "estimate_mode2": est.L, "paper": L_PAPER_DCDC, "spectral_x": L_2x,
    }  # fmt: skip
    # a 4 x 4 patch of the paper's grid; beta is split as on the full 40,000-cell grid
    lo = np.array([1.0, 5.4])
    X = RectangularPartition.uniform(lo, lo + 4 * 0.005, [4, 4])
    r = np.full(2, 0.0025)
    dc = {}
    for w_bar in ([0.0, 0.0], [0.01, 0.0]):
        w_bar = np.array(w_bar)
        for kind in ("paper", "corrected"):
            ab = build_scenario_abstraction(
                dcdc_simulate, X, [[1.0], [2.0]], w_bar, TAU, FlowLipschitz(L_model), 0.01,
                0.01 / (40_000 * 2 / 32), kind, np.random.default_rng(1),
            )  # fmt: skip
            exact = max(
                float((np.abs(dcdc_flow(m)[0]) @ r + np.abs(dcdc_flow(m)[1]) @ w_bar).max())
                for m in (1, 2)
            )
            key = f"w_bar={w_bar.tolist()} {kind}"
            dc[key] = {
                "N": ab.n_samples, "gamma": ab.gamma, "max_reach": float(ab.reach.max()),
                "exact_reach": exact, "transitions": ab.n_transitions(),
            }  # fmt: skip
            print(f"  w_bar = {w_bar.tolist()!s:11s} {kind:9s} N = {ab.n_samples}  "
                  f"gamma = {ab.gamma:.2e}  reach radius <= {ab.reach.max():.2e}  "
                  f"(exact {exact:.2e}, cell half-width 2.5e-03)")  # fmt: skip
    out["dcdc_patch"] = dc
    save("nahs2024_kazemi", out)
    print("saved", "reproductions/results/nahs2024_kazemi.json")


if __name__ == "__main__":
    main()
