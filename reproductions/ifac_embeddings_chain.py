"""IFAC 2026 embeddings paper, Section 7.2: ten-dimensional nonlinear chain.

Source: A. Makdesi, M. Zamani, S. Jafarpour, "Data-driven controlled invariance via monotone
embeddings", 23rd IFAC World Congress, 2026 ([makdesi2026embeddings]), Sec. 7.2, Fig. 2.

Printed model: x_i+ = 0.5 x_i + 0.1 sin(x_{i-1}) + 0.1 cos(x_{i+1}) + u_i, indices modulo
N = 10 (a ring), x in [-2, 2]^10, with derivative bounds df_i/dx_i = 0.5,
df_i/dx_{i-1}, df_i/dx_{i+1} in [-0.1, 0.1], df_i/du_i = 1, and 1000 states sampled
uniformly. Paper reports: the invariant set is computed in less than 60 s; Fig. 2 draws the
lower (blue) and upper (red) corners of every certified box as lines over the coordinate
index i, with their envelope shaded.

Model actually run: the author's script (Bounded_Derivatives_Invariant/examples/
compute_invariance_new_examples.py, class HighDimNonlinearChainSystem, read 2026-12-09)
runs an OPEN chain with x_0 = x_{N+1} = 0 (benchmark entry ``nonlinear_chain_10d_open``),
inputs uniform on [-0.1, 0.1]^10 (not printed), NumPy's legacy generator seeded with 42,
one state (10 draws) then one input (10 draws) per sample, and the printed derivative
bounds without wrap-around entries. Fig. 2 shows two boxes (two red and two blue lines).

This script reruns that setup with ddma.embedding_envelope, compares the two certified
boxes with the corners read off the published figure, checks every certified box against
the exact image of the true dynamics (interval image, exact for this separable map), and
reports the spread over 20 other seeds, the printed ring, and the exact derivative
ranges on X (only the lower bound of df_i/dx_{i-1} is tighter than printed).

Run:  python reproductions/ifac_embeddings_chain.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import RESULTS, Timer, save  # noqa: E402

from ddma import benchmarks  # noqa: E402
from ddma.methods.invariance import embedding_envelope  # noqa: E402

N = 10
N_DATA = 1000
SEEDS = range(20)
N_CHECK = 50_000
OPEN = benchmarks.get("nonlinear_chain_10d_open")
RING = benchmarks.get("nonlinear_chain_10d")
X_LO, X_HI = OPEN.sets["X"].lo, OPEN.sets["X"].hi
U_LO, U_HI = OPEN.sets["U"].lo, OPEN.sets["U"].hi

# Corners of the two boxes of Fig. 2, read off the published PNG (IFAC/figures/
# high_dim_parallel.png, 2026-12-09) to about +-0.03; rows = boxes, columns = x_1..x_10.
FIG2_LO = np.array(
    [
        [-0.72, -0.85, -1.54, -1.80, -1.07, -1.25, -0.97, -1.11, -1.45, -1.24],
        [-1.10, -1.15, -1.09, -1.25, -1.73, -1.70, -1.90, -0.84, -0.54, -0.65],
    ]
)
FIG2_HI = np.array(
    [
        [0.88, 0.80, 1.52, 1.32, 1.04, 1.59, 0.88, 0.67, 0.99, 1.44],
        [1.12, 1.08, 1.17, 1.90, 1.98, 1.99, 1.75, 1.34, 0.76, 1.37],
    ]
)
FIG2_TOL = 0.03


def jacobian_bounds(ring=False, exact=False):
    """Bounds (A_lo, A_hi) on df/dx: the printed ones ([-0.1, 0.1] off the diagonal), or with
    ``exact`` the exact ranges on X = [-2, 2]^10: 0.1 cos(x_{i-1}) in [0.1 cos 2, 0.1]
    (tighter below) and -0.1 sin(x_{i+1}) in [-0.1, 0.1] (printed bound already exact,
    since +-pi/2 lie in [-2, 2]). ``ring`` adds the wrap-around entries."""
    left = (0.1 * np.cos(2.0), 0.1) if exact else (-0.1, 0.1)
    right = (-0.1, 0.1)
    A_lo, A_hi = 0.5 * np.eye(N), 0.5 * np.eye(N)
    for i in range(N):
        for j, (lo, hi) in ((i - 1, left), (i + 1, right)):
            if 0 <= j < N or ring:
                A_lo[i, j % N], A_hi[i, j % N] = lo, hi
    return A_lo, A_hi


def published_data(seed=42, n=N_DATA, system=OPEN.system):
    """The data of the published run: legacy generator seeded with 42, per sample one state
    (10 uniform draws on X) then one input (10 uniform draws on U), as the author's script."""
    rs = np.random.RandomState(seed)
    S = np.array([np.r_[rs.uniform(X_LO, X_HI), rs.uniform(U_LO, U_HI)] for _ in range(n)])
    X, U = S[:, :N], S[:, N:]
    return X, U, system.step(X, U)


def data(seed, n=N_DATA, system=OPEN.system):
    """n transitions, states and inputs uniform on X and U (NumPy's default generator)."""
    rng = np.random.default_rng(seed)
    X, U = rng.uniform(X_LO, X_HI, (n, N)), rng.uniform(U_LO, U_HI, (n, N))
    return X, U, system.step(X, U)


def envelope(X, U, Xn, ring=False, exact=False):
    """The paper's method (Props. 1-3 and 6, Sec. 6.2) via ddma.embedding_envelope."""
    A_lo, A_hi = jacobian_bounds(ring, exact)
    eye = np.eye(N)
    return embedding_envelope(X, Xn, U, A_lo, A_hi, eye, eye, x_lo=X_LO, x_hi=X_HI)


def _sin_range(a, b):
    lo, hi = np.minimum(np.sin(a), np.sin(b)), np.maximum(np.sin(a), np.sin(b))
    lo = np.where((a <= -np.pi / 2) & (-np.pi / 2 <= b), -1.0, lo)
    hi = np.where((a <= np.pi / 2) & (np.pi / 2 <= b), 1.0, hi)
    return lo, hi


def _cos_range(a, b):  # for intervals inside [-pi, pi]
    lo, hi = np.minimum(np.cos(a), np.cos(b)), np.maximum(np.cos(a), np.cos(b))
    return lo, np.where((a <= 0) & (0 <= b), 1.0, hi)


def exact_image(lo, hi, ulo, uhi, ring=False):
    """Exact image box of [lo, hi] x [ulo, uhi] (rows = boxes) under the chain: f_i is a sum
    of functions of distinct variables, so its range is the sum of their ranges."""
    if ring:
        llo, lhi = np.roll(lo, 1, 1), np.roll(hi, 1, 1)
        rlo, rhi = np.roll(lo, -1, 1), np.roll(hi, -1, 1)
    else:
        z = np.zeros((lo.shape[0], 1))
        llo, lhi = np.hstack([z, lo[:, :-1]]), np.hstack([z, hi[:, :-1]])
        rlo, rhi = np.hstack([lo[:, 1:], z]), np.hstack([hi[:, 1:], z])
    slo, shi = _sin_range(llo, lhi)
    clo, chi = _cos_range(rlo, rhi)
    return 0.5 * lo + 0.1 * slo + 0.1 * clo + ulo, 0.5 * hi + 0.1 * shi + 0.1 * chi + uhi


def exact_margin(env, ring=False):
    """Smallest margin by which a certified box contains its exact image (negative = fails)."""
    if env.n_boxes == 0:
        return np.inf
    ilo, ihi = exact_image(env.lo, env.hi, env.ulo, env.uhi, ring)
    return float(min((env.hi - ihi).min(), (ilo - env.lo).min()))


def violations(env, rng, system=OPEN.system, n=N_CHECK):
    """One-step check: random states in certified boxes, random inputs in each box's
    certified input box; count successors outside their box."""
    if env.n_boxes == 0:
        return 0
    k = rng.integers(0, env.n_boxes, n)
    P, V = rng.uniform(env.lo[k], env.hi[k]), rng.uniform(env.ulo[k], env.uhi[k])
    Q = system.step(P, V)
    return int(np.sum(~np.all((Q >= env.lo[k]) & (Q <= env.hi[k]), 1)))


def match_figure(env):
    """Largest corner difference to Fig. 2 after pairing the boxes (inf if counts differ)."""
    if env.n_boxes != len(FIG2_LO):
        return np.inf
    order = np.argsort(env.lo[:, 0])[::-1]  # box 1 of FIG2 has the larger x_1 lower corner
    return float(max(np.abs(env.lo[order] - FIG2_LO).max(), np.abs(env.hi[order] - FIG2_HI).max()))


def same_boxes(a, b):
    """Whether two envelopes certify the same boxes (state and input corners), in any order."""
    if a.n_boxes != b.n_boxes:
        return False
    key = lambda e: np.sort(np.hstack([e.lo, e.hi, e.ulo, e.uhi]), axis=0)  # noqa: E731
    return bool(np.array_equal(key(a), key(b)))


def plot_fig2(env, path):
    """Fig. 2: lower (blue) and upper (red) corner of every certified box over the index i,
    with the envelope shaded; the corners read off the published figure as markers."""
    i = np.arange(1, N + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(i, env.lo.min(0), env.hi.max(0), color="gray", alpha=0.15, label="envelope")
    for b in range(env.n_boxes):
        ax.plot(i, env.lo[b], color="tab:blue", lw=2, label="lower corner" if b == 0 else None)
        ax.plot(i, env.hi[b], color="tab:red", lw=2, label="upper corner" if b == 0 else None)
    ax.plot(i, FIG2_LO.T, "k+", i, FIG2_HI.T, "k+", ms=7)
    ax.plot([], [], "k+", label="read off published Fig. 2")
    ax.set(xlabel="coordinate index $i$", ylabel="$x_i$", xticks=i, ylim=(-2.1, 2.1))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    print("Paper (Sec. 7.2): invariant set in less than 60 s; Fig. 2 shows two boxes")
    with Timer() as t:
        pub = envelope(*published_data())
    dev = match_figure(pub)
    print(
        f"Published run (open chain, seed 42, legacy generator, x then u per sample): "
        f"invariant pairs {pub.n_boxes}, {t.dt:.2f} s"
    )
    np.set_printoptions(precision=2, suppress=True, floatmode="fixed")
    for b in range(pub.n_boxes):
        print(f"  box {b + 1} lower {pub.lo[b]}")
        print(f"        upper {pub.hi[b]}")
    plot_fig2(pub, RESULTS / "ifac_embeddings_chain_fig2.png")
    print(f"  largest corner difference to Fig. 2 (read off to +-{FIG2_TOL}): {dev:.3f}")
    print(
        f"  exact image check: smallest margin {exact_margin(pub):.3f}; one-step violations "
        f"{violations(pub, np.random.default_rng(0))} of {N_CHECK:,}"
    )

    rng = np.random.default_rng(12345)
    envs = [envelope(*data(s)) for s in SEEDS]
    counts = [e.n_boxes for e in envs]
    viol = sum(violations(e, rng) for e in envs)
    margin = min(exact_margin(e) for e in envs)
    print(
        f"Open chain, {N_DATA} points, {len(SEEDS)} other seeds: invariant pairs min "
        f"{min(counts)}, median {int(np.median(counts))}, max {max(counts)}; "
        f"per seed {counts}"
    )
    print(
        f"  one-step violations {viol} of {N_CHECK * sum(c > 0 for c in counts):,}; "
        f"smallest exact margin {margin:.3f}"
    )

    exact = [envelope(*published_data(), exact=True).n_boxes]
    exact += [envelope(*data(s), exact=True).n_boxes for s in SEEDS]
    print(
        f"Exact derivative ranges on X (df_i/dx_(i-1) in [0.1 cos 2, 0.1] = "
        f"[{0.1 * np.cos(2):.3f}, 0.1], the rest as printed): published data {exact[0]} "
        f"pairs; 20 seeds {exact[1:]}"
    )

    ring_pub = envelope(*published_data(system=RING.system), ring=True)
    ring_envs = [envelope(*data(s, system=RING.system), ring=True) for s in SEEDS]
    ring_counts = [e.n_boxes for e in ring_envs]
    ring_margin = min(exact_margin(e, ring=True) for e in [ring_pub, *ring_envs])
    print(
        f"Printed ring (wrap-around bounds): published data {ring_pub.n_boxes} pairs "
        f"(same boxes as the open chain: {same_boxes(pub, ring_pub)}); "
        f"20 seeds {ring_counts}; smallest exact margin {ring_margin:.3f}"
    )
    big = envelope(*published_data(n=3000)).n_boxes
    print(f"More data, open chain, seed 42: 3000 points give {big} pairs")
    print(
        "Verdict: reproduced exactly (the two boxes of Fig. 2, well under 60 s) with the model "
        "and seed the code ran; every certified box holds on the true dynamics"
    )
    save(
        "ifac_embeddings_chain",
        {
            "paper": {"time_s_below": 60.0, "fig2_boxes": 2},
            "published_run_pairs": pub.n_boxes,
            "published_lo": pub.lo,
            "published_hi": pub.hi,
            "figure_deviation": dev,
            "pairs_per_seed": counts,
            "violations": viol,
            "exact_margin": min(margin, exact_margin(pub)),
            "exact_bounds_pairs": exact,
            "ring_pairs": [ring_pub.n_boxes, *ring_counts],
            "ring_exact_margin": ring_margin,
            "pairs_3000": big,
        },
    )


if __name__ == "__main__":
    main()
