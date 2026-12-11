"""IFAC 2026 controlled-invariance paper, Section 6.1: adaptive cruise control, Fig. 1.

Source: A. Makdesi, M. Zamani, "Data-driven synthesis of controlled invariant sets for
monotone systems", 23rd IFAC World Congress, 2026 ([makdesi2026synthesis]), Sec. 6 and 6.1,
Fig. 1. Method: Props. 1-3, Thm. 1 and Algorithms 1-2 (Secs. 4-5), which ddma implements as
``ddma.methods.invariance.monotone_envelope``.

Paper reports (Sec. 6.1): from N = 1000 transitions, |T| = 2,334,263 valid intersection
vectors, a skyline of |T*| = 61 points (Fig. 1), maximal safe inputs "from approximately
0 N down to -3500 N", 80 s for the intersections and 30 s for the skyline.

The published run. The author's script (``Code/test_acc_example.py`` in the paper's folder,
read 2026-12-09) seeds NumPy's legacy generator with 42 and draws, per sample, z, h, v_f,
the follower force u and the leader force a, all uniform (``published_data``). It steps eqs.
(14)-(17) by Euler with tau = 0.8 s without clipping the stepped velocities (velocities are
clipped only inside the vector field, with a 1e-6 threshold at rest; ``published_step``).
The algorithm is then given the placeholder W = [-0.01, 0.01] in every state coordinate
(the script calls it "a major simplification"), not the leader force range the paper
states. With exactly these data and W, ddma regenerates the published numbers: 2,334,263
distinct valid intersections (``count_valid_intersections``, the original's rounding to 8
decimals), the same 61 skyline points and the same maximal input per point
(``data/ifac2026_acc_published_skyline.csv``, read from the author's result file).

What the figure claims and what is certified. Secs. 6, 6.1 and 7 present the 61 points as
a robust safe region for every leader force in [F_min, F_max]. The certificate of Thm. 1
needs an additive disturbance in state units with known bounds (eq. (1)); the leader force
enters through the dynamics and was not in W, so nothing is certified for the stated range
(known issue in the benchmark entry ``acc_force_ifac`` and paper erratum 1). The script
shows it in two ways:

* one step with hard braking (a = F_min) takes every certified (corner, input) pair out of
  its own lower set, and a random leader force takes some out too;
* a sound variant: write the leader's effect as an additive disturbance on z,
  w_z in [-tau F_max / m, -tau F_min / m] (this bounds the effect of a in all three branches
  of (16)). Then x'_eff,z = x'_z + tau (F_max - F_min) / m, and category C_z of (10) needs the
  observed leader speed to grow by at least tau (F_max - F_min) / m = 3.92 m/s in one step,
  while it can grow by at most tau (F_max - f0) / m = 1.54 m/s. C_z is empty for any data, so
  the sound method certifies nothing (new elementary argument made in ddma, from (5), (10),
  (16); not from a published source). This holds for any nominal map, and it is a limit of
  the additive-disturbance method, not a proof that no robust controlled invariant set
  exists.

Monotonicity. The script's Euler step is not monotone at rest: with the 1e-6 threshold and
no clipping of the stepped velocities, a follower at v_f = 1e-5 braking hard ends at a
negative speed while one at v_f = 0 stays at 0, and a leader just above rest moves z past 0.
The data of the published run are therefore not from a monotone map near v = 0 either (the
benchmark entry ``acc_force_ifac`` clips the stepped velocities, which restores
monotonicity).

Run:  python reproductions/ifac2026_acc_invariant.py
"""

from pathlib import Path

import numpy as np
from common import RESULTS, Timer, save

from ddma.methods.invariance import monotone_envelope

# Sec. 6, parameters from [ivanova2022lazy] (as in the author's script)
M, F0, F1, F2, G = 1370.0, 51.0709, 0.3494, 0.4161, 9.81
F_MIN, F_MAX = -0.3 * M * G, 0.2 * M * G
TAU, V_MAX, D_MIN = 0.8, 30.0, 10.0
X_LO, X_HI = np.array([-30.0, -50.0, 0.0]), np.array([0.0, -10.0, 30.0])  # (z, h, v_f)
SAFE_HI = np.array([np.inf, -D_MIN, V_MAX])  # v_f <= 30, h <= -10 (lower closed)
W_PUBLISHED = 0.01  # the script's placeholder, per state coordinate
N_DATA = 1000
PUBLISHED = Path(__file__).resolve().parent / "data" / "ifac2026_acc_published_skyline.csv"
PAPER = {
    "valid_intersections": 2334263,
    "skyline_points": 61,
    "max_safe_input_range_N": [-3500.0, 0.0],
    "time_intersections_s": 80.0,
    "time_skyline_s": 30.0,
}


def _alpha(F, v):
    """Force balance alpha(F, v) of eq. (14), with v clipped at 0 as in the script."""
    v = max(v, 0.0)
    return F - (F0 + F1 * v + F2 * v**2)


def _follower(v, u):
    """m dv_f/dt / m of eq. (15), the script's version (rest below 1e-6)."""
    return _alpha(u, v) / M if v > 1e-6 else max(_alpha(u, 0.0), 0.0) / M


def _leader(vl, a):
    """m dv_l/dt / m of eq. (16), the script's version (v_l clipped to [0, v_max])."""
    vc = max(0.0, min(vl, V_MAX))
    if abs(vc) < 1e-6:
        return max(_alpha(a, vc), 0.0) / M
    if abs(vc - V_MAX) < 1e-6:
        return min(_alpha(a, vc), 0.0) / M
    return _alpha(a, vc) / M


def published_step(x, u, a):
    """One Euler step (tau = 0.8 s) of eqs. (15)-(17) in x = (z, h, v_f), exactly as the
    author's script computes it (stepped velocities are not clipped).

    ``x`` has shape (3,) or (K, 3); ``u`` and ``a`` are scalars or arrays of length K."""
    x = np.atleast_2d(np.asarray(x, float))
    u = np.broadcast_to(np.asarray(u, float).reshape(-1), (len(x),))
    a = np.broadcast_to(np.asarray(a, float).reshape(-1), (len(x),))
    out = np.empty_like(x)
    for k, ((z, h, v), uk, ak) in enumerate(zip(x, u, a)):
        out[k] = (z, h, v) + TAU * np.array([-_leader(-z, ak), v + z, _follower(v, uk)])
    return out


def published_data(n=N_DATA, seed=42):
    """The data of the published run: NumPy's legacy generator seeded with 42; per sample
    z, h, v_f, u, a uniform (in that order), successor by ``published_step``.

    Returns X (n, 3), U (n, 1), A (n,) (leader forces) and Xn (n, 3)."""
    rs = np.random.RandomState(seed)  # legacy generator, global state untouched
    S = np.array(
        [
            [rs.uniform(X_LO[0], X_HI[0]), rs.uniform(X_LO[1], X_HI[1]),
             rs.uniform(X_LO[2], X_HI[2]), rs.uniform(F_MIN, F_MAX, size=1)[0],
             rs.uniform(F_MIN, F_MAX)]
            for _ in range(n)
        ]
    )  # fmt: skip
    X, U, A = S[:, :3], S[:, 3:4], S[:, 4]
    return X, U, A, published_step(X, U[:, 0], A)


def envelope(X, U, Xn, w_lo, w_hi):
    """Thm. 1 / Prop. 3 of the paper via ``ddma.methods.invariance.monotone_envelope``."""
    return monotone_envelope(
        X, Xn, U, w_lo, w_hi, x_hi=SAFE_HI, u_lo=[F_MIN], u_hi=[F_MAX]
    )  # fmt: skip


def count_valid_intersections(X, Xn, w_lo, w_hi, tol=1e-9, decimals=8):
    """Number of distinct valid intersection vectors |T| (Sec. 4.2, Algorithm 1), counted
    as the author's script does: tolerance 1e-9 in (6) and (10), T rounded to 8 decimals.

    ``monotone_envelope`` drops dominated partial corners early and never lists all of T;
    this enumeration exists only to regenerate the reported count (n = 3 only)."""
    E = Xn + (np.asarray(w_hi, float) - np.asarray(w_lo, float))  # eq. (5)
    if X.shape[1] != 3:
        raise ValueError("count_valid_intersections handles three state coordinates only")
    c1, c2, c3 = (np.flatnonzero(E[:, j] <= X[:, j] + tol) for j in range(3))  # eq. (10)
    parts = []
    for a in c1:
        m2 = np.minimum(X[a], X[c2])
        ok = (m2[:, 0] >= E[a, 0] - tol) & (m2[:, 1] >= E[c2, 1] - tol)  # partial (6)
        b, m2 = c2[ok], m2[ok]
        if len(b) == 0:
            continue
        T = np.minimum(m2[:, None, :], X[c3][None])  # eq. (7)
        ok = (
            (T[:, :, 0] >= E[a, 0] - tol)
            & (T[:, :, 1] >= E[b, 1][:, None] - tol)
            & (T[:, :, 2] >= E[c3, 2][None] - tol)
        )  # eq. (6)
        parts.append(np.round(T[ok], decimals))
    if not parts:
        return 0
    return len(np.unique(np.concatenate(parts), axis=0))


def corner_inputs(env):
    """Largest certified input u_max(T*) for every skyline corner (the single element of
    B_TU(T*) of Sec. 5.1, the input being scalar), in the order of ``env.corners``."""
    out = np.empty(env.n_corners)
    for i, c in enumerate(env.corners):
        same = np.all(env.pairs_T == c, axis=1)
        out[i] = env.pairs_U[same, 0].max()
    return out


def load_published():
    """The published skyline (61 corners T* = (z, h, v_f) and u_max), sorted."""
    rows = [r for r in PUBLISHED.read_text().splitlines() if r and not r.startswith("#")]
    assert rows[0] == "z,h,v_f,u_max", rows[0]
    P = np.array([[float(v) for v in r.split(",")] for r in rows[1:]])
    return P[:, :3], P[:, 3]


def lexsorted(T, *cols):
    """Rows of T (and matching cols) in lexicographic order."""
    o = np.lexsort(T.T[::-1])
    return (T[o],) + tuple(c[o] for c in cols)


def leaving(env, a):
    """Number of certified (corner, input) pairs whose successor under leader force(s)
    ``a`` leaves the corner's own lower set (Prop. 3, eq. (12), says none should)."""
    nxt = published_step(env.pairs_T, env.pairs_U[:, 0], a)
    return int(np.sum(np.any(nxt > env.pairs_T + 1e-9, axis=1)))


def leaving_region(env, a):
    """Number of certified (corner, input) pairs whose successor under leader force(s)
    ``a`` leaves the whole region S = lower closure of T* (Thm. 1 says none should)."""
    nxt = published_step(env.pairs_T, env.pairs_U[:, 0], a)
    return int(np.sum(~env.contains(nxt)))


def sound_leader_bounds():
    """Additive bounds on z that contain the leader force's effect, a in [F_min, F_max]:
    w_z in [-tau F_max / m, -tau F_min / m] (free branch of (16); the saturated branches
    give subintervals). Zero on h and v_f."""
    return (np.array([-TAU * F_MAX / M, 0.0, 0.0]), np.array([-TAU * F_MIN / M, 0.0, 0.0]))


def plot(T, u, Tp, path):
    """Fig. 1 in the original coordinates (v_l, d, v_f): the 61 skyline points coloured by
    u_max, with the published points as open circles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6.6, 5.2))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(-T[:, 0], -T[:, 1], T[:, 2], c=u, cmap="viridis", s=28, depthshade=False)
    ax.scatter(-Tp[:, 0], -Tp[:, 1], Tp[:, 2], s=80, facecolors="none", edgecolors="k",
               linewidths=0.6, label="published (author's result file)")  # fmt: skip
    ax.set(xlabel="$v_l$ [m/s]", ylabel="$d$ [m]", zlabel="$v_f$ [m/s]",
           xlim=(0, V_MAX), ylim=(D_MIN, 50), zlim=(0, V_MAX))  # fmt: skip
    ax.view_init(22, -55)
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1, label="max safe input $u_{max}$ [N]")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(
        "IFAC 2026 Fig. 1: skyline T* (61 points) of the published run\n"
        "(W = ±0.01 placeholder: NOT certified for leader forces in [F_min, F_max])",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    print(
        "Paper (Sec. 6.1): |T| = 2,334,263 valid intersections, |T*| = 61 skyline points, "
        "u_max from about 0 to -3500 N; 80 s + 30 s"
    )
    X, U, A, Xn = published_data()
    w = np.full(3, W_PUBLISHED)
    with Timer() as t_env:
        env = envelope(X, U, Xn, -w, w)
    with Timer() as t_cnt:
        n_valid = count_valid_intersections(X, Xn, -w, w)
    T, u = lexsorted(env.corners, corner_inputs(env))
    Tp, up = load_published()
    same_T = T.shape == Tp.shape and np.abs(T - Tp).max() < 1e-8
    du = float(np.abs(u - up).max()) if same_T else np.inf
    same_u = du < 1e-6
    print(
        f"Published run (seed 42, legacy generator; W = ±{W_PUBLISHED} per coordinate): "
        f"|T| = {n_valid:,} ({t_cnt.dt:.1f} s), |T*| = {env.n_corners} ({t_env.dt:.1f} s), "
        f"{len(env.pairs_T)} (corner, input) pairs"
    )
    print(
        f"  same corners as the author's result file: {same_T}; same u_max (within 1e-6 N): "
        f"{same_u}"
    )
    print(
        f"  u_max ranges from {u.min():.0f} N to {u.max():.0f} N "
        f"({int(np.sum(u > 0))} corners allow a positive force)"
    )
    n_brake = leaving(env, F_MIN)
    rng = np.random.default_rng(0)
    n_rand = leaving(env, rng.uniform(F_MIN, F_MAX, len(env.pairs_T)))
    moving = int(np.sum((env.pairs_T[:, 0] < 0) | (env.pairs_T[:, 2] > 0)))
    s_brake, s_zero = leaving_region(env, F_MIN), leaving_region(env, 0.0)
    print(
        f"Robustness to the leader (Prop. 3 says 0 leave): hard braking a = F_min: "
        f"{n_brake} of {len(env.pairs_T)} pairs leave their lower set; one random leader "
        f"force each: {n_rand} leave; pairs with a moving car at the corner: {moving}"
    )
    print(
        f"  leaving the whole region S (Thm. 1 says 0): {s_brake} with a = F_min, {s_zero} "
        f"with a = 0 (no leader force)"
    )
    wlo, whi = sound_leader_bounds()
    sound = envelope(X, U, Xn, wlo, whi)
    E = Xn + (whi - wlo)
    print(
        f"Sound variant (leader effect as additive w_z in [{wlo[0]:.3f}, {whi[0]:.3f}] m/s): "
        f"|C_z| = {int(np.sum(E[:, 0] <= X[:, 0]))}, |T*| = {sound.n_corners} (needs a leader "
        f"speed gain >= {whi[0] - wlo[0]:.2f} m/s per step; the largest possible is "
        f"{TAU * (F_MAX - F0) / M:.2f} m/s)"
    )
    print(
        "Verdict: Fig. 1 regenerated exactly (2,334,263 intersections, 61 points, same inputs) "
        "with the author's seed and the placeholder W; it is not certified for the stated "
        "leader-force range, and the sound formulation certifies nothing"
    )
    plot(T, u, Tp, RESULTS / "ifac2026_acc_fig1.png")
    save(
        "ifac2026_acc_invariant",
        {
            "paper": PAPER,
            "valid_intersections": n_valid,
            "skyline_points": env.n_corners,
            "pairs": len(env.pairs_T),
            "matches_published_corners": bool(same_T),
            "max_abs_diff_u_max": du,
            "u_max_range_N": [float(u.min()), float(u.max())],
            "pairs_leaving_hard_braking": n_brake,
            "pairs_leaving_random_leader": n_rand,
            "pairs_leaving_region_hard_braking": s_brake,
            "pairs_leaving_region_zero_force": s_zero,
            "sound_variant_skyline_points": sound.n_corners,
            "skyline": np.hstack([T, u[:, None]]),
        },
    )


if __name__ == "__main__":
    main()
