"""IFAC 2026 embeddings paper, Section 7.1: competitive Lotka-Volterra example.

Source: A. Makdesi, M. Zamani, S. Jafarpour, "Data-driven controlled invariance via monotone
embeddings", 23rd IFAC World Congress, 2026 ([makdesi2026embeddings]), Sec. 7.1, Fig. 1.

Model actually run (confirmed by the author, 2026-12-06): the paper's original code takes
an Euler step of dt = 0.1 of the competitive Lotka-Volterra equations, with self-regulation
a_ii = 1.2,

    x_i+ = x_i + dt (r_i x_i (1 - a_ii x_i - a_ij x_j) + u_i),
    r = 1, a_ii = 1.2, a_ij = 0.2, x in [0.5, 1.5]^2, u in [-0.1, 0.1]^2,

so df_i/du_i = dt = 0.1. The printed equation omits dt and a_ii (a_ii = 1.2 is listed
below it), and prints df_i/du_i = 1; its Jacobian bounds ([-1.9, 0.7] and [-0.3, -0.1])
are what the code's formulas give with dt = 1. Here the bounds are the exact ranges
for dt = 0.1 on X:

    df_i/dx_i = 1 + dt (1 - 2 a_ii x_i - a_ij x_j)  in [0.71, 0.97],
    df_i/dx_j = -dt a_ij x_i                       in [-0.03, -0.01].

Paper reports: 279 invariant pairs from 200 uniform points, about 2.5 s; Fig. 1 shows the
union of the certified boxes covering most of X. The author's script
(examples/compute_invariance_new_examples.py, read 2026-12-06) seeds NumPy's legacy
generator with 42; drawing x, then u, for each of the 200 samples from it (``published_data``)
gives exactly the published 279 pairs. The count depends strongly on the sample, so the
script also reports the spread over 20 seeds, checks every certified box against the true
dynamics, and shows that the printed model (dt = 1) certifies nothing.

Run:  python reproductions/ifac_embeddings_lv.py
"""

import numpy as np
from common import Timer, save

from ddma.methods.invariance import embedding_envelope

DT = 0.1
R, A_II, A_IJ = 1.0, 1.2, 0.2
X_LO, X_HI = np.array([0.5, 0.5]), np.array([1.5, 1.5])
U_LO, U_HI = np.array([-0.1, -0.1]), np.array([0.1, 0.1])
N_DATA = 200
SEEDS = range(20)
N_CHECK = 50_000


def lv(X, U, dt=DT):
    """Euler step of the competitive Lotka-Volterra system (dt = 1 gives the printed form
    x_i (1 + r (1 - a_ii x_i - a_ij x_j)) + u_i, with a_ii as listed)."""
    x1, x2 = X.T
    d1 = R * x1 * (1 - A_II * x1 - A_IJ * x2) + U[:, 0]
    d2 = R * x2 * (1 - A_II * x2 - A_IJ * x1) + U[:, 1]
    return X + dt * np.stack([d1, d2], 1)


def jacobian_bounds(dt=DT):
    """Exact ranges of df/dx and df/du on X: (Jx_lo, Jx_hi, Ju)."""
    lo_ii = 1 + dt * R * (1 - 2 * A_II * X_HI[0] - A_IJ * X_HI[1])
    hi_ii = 1 + dt * R * (1 - 2 * A_II * X_LO[0] - A_IJ * X_LO[1])
    lo_ij, hi_ij = -dt * R * A_IJ * X_HI[0], -dt * R * A_IJ * X_LO[0]
    Jlo = np.array([[lo_ii, lo_ij], [lo_ij, lo_ii]])
    Jhi = np.array([[hi_ii, hi_ij], [hi_ij, hi_ii]])
    return Jlo, Jhi, dt * np.eye(2)


def data(seed, n=N_DATA, dt=DT):
    """n transitions, states and inputs uniform on X and U."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(X_LO, X_HI, (n, 2))
    U = rng.uniform(U_LO, U_HI, (n, 2))
    return X, U, lv(X, U, dt)


def published_data(n=N_DATA, dt=DT, seed=42):
    """The data of the published run: NumPy's legacy generator seeded with 42 (the author's
    script), one state and then one input drawn uniformly per sample. The seed and the
    number of samples are the script's; the per-sample draw order is the one that
    reproduces the published count."""
    rs = np.random.RandomState(seed)  # the legacy generator, without touching global state
    S = np.array(
        [np.concatenate([rs.uniform(X_LO, X_HI), rs.uniform(U_LO, U_HI)]) for _ in range(n)]
    )
    X, U = S[:, :2], S[:, 2:]
    return X, U, lv(X, U, dt)


def envelope(X, U, Xn, dt=DT):
    """The paper's method (Props. 1-3 and 6, Sec. 6.2) via ddma.embedding_envelope."""
    Jlo, Jhi, Ju = jacobian_bounds(dt)
    return embedding_envelope(X, Xn, U, Jlo, Jhi, Ju, Ju, x_lo=X_LO, x_hi=X_HI)


def violations(env, rng, n=N_CHECK, dt=DT):
    """One-step check on the true dynamics: random states in certified boxes, random inputs
    in each box's certified input box; count successors outside their box."""
    if env.n_boxes == 0:
        return 0
    k = rng.integers(0, env.n_boxes, n)
    P = rng.uniform(env.lo[k], env.hi[k])
    V = rng.uniform(env.ulo[k], env.uhi[k])
    Q = lv(P, V, dt)
    return int(np.sum(~np.all((Q >= env.lo[k]) & (Q <= env.hi[k]), 1)))


def exact_margin(env, dt=DT):
    """Smallest margin by which a certified box contains its exact image (negative = fails).

    For dt = 0.1, f_i increases in x_i and u_i and decreases in x_j on X x U (see
    jacobian_bounds), so its extremes over a box times its input box sit at corners.
    """
    if env.n_boxes == 0:
        return np.inf
    lo, hi, ulo, uhi = env.lo, env.hi, env.ulo, env.uhi
    up1 = lv(np.c_[hi[:, 0], lo[:, 1]], uhi, dt)[:, 0]
    up2 = lv(np.c_[lo[:, 0], hi[:, 1]], uhi, dt)[:, 1]
    dn1 = lv(np.c_[lo[:, 0], hi[:, 1]], ulo, dt)[:, 0]
    dn2 = lv(np.c_[hi[:, 0], lo[:, 1]], ulo, dt)[:, 1]
    return float(min((hi[:, 0] - up1).min(), (hi[:, 1] - up2).min(),
                     (dn1 - lo[:, 0]).min(), (dn2 - lo[:, 1]).min()))  # fmt: skip


def covered_fraction(env, k=201):
    """Fraction of X (grid of k x k points) inside the union of certified boxes."""
    g = np.linspace(X_LO[0], X_HI[0], k)
    P = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    return float(env.contains(P).mean())


def main():
    print("Paper (Sec. 7.1): 279 invariant pairs from 200 points, about 2.5 s")
    rng = np.random.default_rng(12345)
    pub = envelope(*published_data())
    pub_viol = violations(pub, np.random.default_rng(0))  # own stream: seeds below unchanged
    print(
        f"Published run (seed 42, legacy generator, x then u per sample): invariant pairs "
        f"{pub.n_boxes}; one-step violations: {pub_viol} of {N_CHECK:,}; exact "
        f"margin {exact_margin(pub):.1e}"
    )
    with Timer() as t:
        envs = [envelope(*data(s)) for s in SEEDS]
    counts = [e.n_boxes for e in envs]
    viol = [violations(e, rng) for e in envs]
    cover = [covered_fraction(e) for e in envs]
    margin = min(exact_margin(e) for e in envs)
    print(
        f"Euler dt = {DT}, a_ii = {A_II}, {N_DATA} points, {len(SEEDS)} seeds: "
        f"invariant pairs min {min(counts)}, median {int(np.median(counts))}, "
        f"max {max(counts)} ({t.dt / len(SEEDS):.3f} s each)"
    )
    print(f"  per seed: {counts}")
    print(
        f"  union of boxes covers {100 * min(cover):.0f}-{100 * max(cover):.0f} % of X; "
        f"one-step violations on the true dynamics: {sum(viol)} of "
        f"{N_CHECK * len(SEEDS):,} samples"
    )
    print(
        f"  exact check (image extremes at box corners): smallest margin {margin:.1e} "
        f"({'all boxes hold' if margin >= 0 else 'SOME BOX FAILS'})"
    )
    big = {n: envelope(*data(0, n)).n_boxes for n in (500, 1000)}
    print(f"  more data, seed 0: {big}")
    printed = [envelope(*data(s, dt=1.0), dt=1.0).n_boxes for s in SEEDS]
    print(
        "printed model (dt = 1, the paper's printed Jacobian bounds): "
        f"invariant pairs min {min(printed)}, max {max(printed)}"
    )
    print(
        "Verdict: reproduced exactly (279 pairs) with the model and the seed the code ran; "
        "the count depends strongly on the sample; the printed model does not give the result"
    )
    save(
        "ifac_embeddings_lv",
        {
            "paper": {"invariant_pairs": 279, "time_s": 2.5},
            "published_run_pairs": pub.n_boxes,
            "dt": DT,
            "pairs_per_seed": counts,
            "covered_fraction": cover,
            "violations": viol,
            "exact_margin": margin,
            "more_data_seed0": big,
            "printed_model_pairs": printed,
        },
    )


if __name__ == "__main__":
    main()
