"""Girard and Pappas 2007, the two safety examples whose data are not printed, rerun with
data generated here ("reproduced with our own data", docs/REPRODUCTION.md).

1. **Automatica Sec. 6.1** ([girard2007constrained]). The ten-dimensional system, its input
   set and its initial box are printed; the five- and seven-dimensional approximations (ASILIS
   heuristic) and the unsafe disk are not. Generated here: the projections (ddma's best
   invariant subspace of each dimension, spectral projection, as in
   ``automatica2007_girard.py``) and a family of unsafe disks.
2. **TAC Sec. 8.2** ([girard2007approximation]). A 100-dimensional system with a
   6-dimensional unstable subspace and a stable part "chosen at random", observed through
   two outputs; nothing else is printed. Generated here (seeded): the whole system (a normal
   and a non-normal random family), the initial box (its centre's stable part scaled by 1,
   0.1 or 0), the time horizon and a family of unsafe disks. The approximations follow
   the paper: projection on the unstable subspace (dimension 6) and on the eigenvectors of
   the 10 eigenvalues with the largest real part.

Claims of the papers checked (exact numbers are not expected to match):

- (C1, Automatica only) the semidefinite-programming precision is much smaller than the
  Lyapunov-equation one, for both approximations;
- (C2) the precision of the larger approximation is much smaller than that of the smaller
  one;
- (C3) there are unsafe sets for which the larger approximation proves the original system
  safe while the smaller one cannot (Fig. 1 of both papers), and for smaller unsafe sets
  (more robust safety) the smaller approximation suffices ("robustness simplifies
  verification", Automatica Sec. 6.1);
- (C4) the precision bounds the output distance on simulated runs (paired initial states,
  same input).

C3 is measured, not assumed: for each of 16 disk centres around the reach set, the script
computes the largest unsafe radius each approximation certifies, r_k = dist(Reach_k, c) -
delta_k (a numerical lower bound: support functions in 720 directions on the time
grid), and the smallest radius at which the smaller approximation can no longer certify,
from (numerically) reachable points of its reach set. The paper's situation holds for the
radii between the two.

Reach sets are computed numerically (support functions of e^{At} on a time grid, trapezoid
rule for the input integral): they are an accurate numerical check, not a certified
enclosure. The precisions themselves are ddma's certified values (Automatica: Algorithm
5.4 via ``projection_bisimulation``; TAC: the Lyapunov-equation bisimulation function of
the stable complement, see ``tac_precision``).

Run:  python reproductions/girard2007_own_data.py [--quick]   (--quick skips the SDP runs)
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from ddma.core import Box
from ddma.core.system.exponential import matrix_exponential
from ddma.methods.approximate_bisimulation import (
    max_quadratic_on_box,
    projection_bisimulation,
    spectral_projection,
)
from ddma.numerics.certificates import sdp_available

N_DIRECTIONS = 720
N_CENTRES = 16
PAPER_6_1 = {5: "4.636 / 2.016", 7: "4.072 / 0.359"}  # Lyapunov / SDP


# ----------------------------------------------------------------------------- reach sets


def output_support(A, B, C, c0, G0, cu, ru, T, steps, n_dir=N_DIRECTIONS):
    """Support data of the output reach set of x' = A x + B u, y = C x on [0, T].

    Initial states in the zonotope c0 + G0 [-1, 1]^p, inputs in the box cu +- ru (any
    measurable signal). Returns ``(L, h, Y)``: unit directions L (n_dir, 2), the support
    function h (steps + 1, n_dir) of the reach set at each grid time, and a reachable output
    Y (steps + 1, n_dir, 2) attaining h (initial state at a vertex, bang-bang input).
    Numerical: trapezoid rule for the input integral."""
    ang = np.linspace(0, 2 * np.pi, n_dir, endpoint=False)
    L = np.c_[np.cos(ang), np.sin(ang)]
    dt = T / steps
    E = matrix_exponential(A * dt)
    G = np.asarray(C, float).copy()  # C e^{A t_k}
    h = np.empty((steps + 1, n_dir))
    Y = np.empty((steps + 1, n_dir, 2))
    in_h = np.zeros(n_dir)  # input part of the support, integral up to t_k
    in_y = np.zeros((n_dir, 2))
    prev = None
    for k in range(steps + 1):
        K = G @ B  # kernel C e^{A s} B at s = t_k, (2, m)
        s = L @ K  # (n_dir, m)
        cur_h = s @ cu + np.abs(s) @ ru
        cur_y = (cu[None, :] + ru[None, :] * np.sign(s)) @ K.T  # (n_dir, 2)
        if prev is not None:
            in_h += dt / 2 * (prev[0] + cur_h)
            in_y += dt / 2 * (prev[1] + cur_y)
        prev = (cur_h, cur_y)
        g = L @ (G @ G0)  # (n_dir, p)
        h[k] = L @ (G @ c0) + np.abs(g).sum(1) + in_h
        Y[k] = (G @ c0)[None, :] + np.sign(g) @ (G @ G0).T + in_y
        G = G @ E
    # The input integral for the reach set at time t_k runs over s in [0, t_k] of
    # C e^{A s} B u(t_k - s); the time-invariant kernel lets one cumulative sum serve all k.
    return L, h, Y


def distance_bounds(L, h, Y, c):
    """``(lower, upper)`` bounds of the distance from ``c`` to the reach set over the time
    grid: lower = min_t max_l (l.c - h(t, l)) (sampled l, so a lower bound if h were exact;
    h uses the trapezoid rule and only grid times are taken, so it is numerical),
    upper = distance to the nearest reachable point in ``Y``."""
    lower = float(np.min(np.max(L @ c - h, axis=1)))
    upper = float(np.min(np.linalg.norm(Y - c, axis=2)))
    return lower, upper


def disk_bands(orig, small, large, delta_small, delta_large, gap):
    """For ``N_CENTRES`` centres at distance ``gap`` outside the original reach set (in the
    directions of its support), the radii for which the large approximation certifies safety
    and the small one cannot: ``(r_cannot_small, r_certify_large, r_certify_small,
    r_true)`` per centre."""
    L, h, Y = orig
    rows = []
    for j in range(N_CENTRES):
        i = j * len(L) // N_CENTRES
        t = int(np.argmax(h[:, i]))
        c = Y[t, i] + gap * L[i]
        true_lo, _ = distance_bounds(*orig, c)
        s_lo, s_hi = distance_bounds(*small, c)
        g_lo, _ = distance_bounds(*large, c)
        rows.append((s_hi - delta_small, g_lo - delta_large, s_lo - delta_small, true_lo))
    return np.array(rows)


def max_output_error(sys1, sys2_A, sys2_B, sys2_C, H, X0: Box, U: Box, T, rng, runs=20):
    """Largest ||y1(t) - y2(t)|| over simulated runs: x2(0) = H x1(0), x1(0) at random
    vertices of X0, the same piecewise-constant input from the vertices of U (exact
    discretisation, 200 steps)."""
    A1, B1, C1 = sys1
    n1, n2 = A1.shape[0], sys2_A.shape[0]
    m = B1.shape[1]
    steps = 200
    dt = T / steps
    Aj = np.block([[A1, np.zeros((n1, n2))], [np.zeros((n2, n1)), sys2_A]])
    Bj = np.r_[B1, sys2_B]
    big = matrix_exponential(np.block([[Aj, Bj], [np.zeros((m, n1 + n2 + m))]]) * dt)
    Ad, Bd = big[: n1 + n2, : n1 + n2], big[: n1 + n2, n1 + n2 :]
    Cj = np.c_[C1, -sys2_C]
    worst = 0.0
    for _ in range(runs):
        x1 = np.where(rng.random(n1) < 0.5, X0.lo, X0.hi)
        z = np.r_[x1, H @ x1]
        for _k in range(steps):
            u = np.where(rng.random(m) < 0.5, U.lo, U.hi)
            z = Ad @ z + Bd @ u
            worst = max(worst, float(np.linalg.norm(Cj @ z)))
    return worst


# ----------------------------------------------------------------------------- Automatica 6.1


def automatica_6_1(sdp: bool = True, T: float = 40.0, steps: int = 2000):
    """Item 1: precisions (C1, C2), unsafe-disk bands (C3) and simulated errors (C4)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import automatica2007_girard as a07

    s = a07.ten_dim()
    w, blocks = a07._blocks(s.A)
    rates = list(np.linspace(0.002, 0.098, 13))
    out = {}
    for k in (5, 7):
        best = None
        for r in range(1, len(blocks) + 1):
            for comb in itertools.combinations(blocks, r):
                if sum(map(len, comb)) != k:
                    continue
                H = spectral_projection(s.A, [i for b in comb for i in b])
                proj, ab = projection_bisimulation(s, basis=H, rates=rates)
                if best is None or ab.delta < best[0]:
                    best = (ab.delta, proj)
        row = {"lyapunov": best[0], "proj": best[1]}
        if sdp and sdp_available():
            row["sdp"] = projection_bisimulation(
                s, basis=best[1].H, method="sdp", objective="precision", rates=rates[::3]
            )[1].delta
        out[k] = row
    X0, U = s.initial, s.input_space
    c0, r0 = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    cu, ru = (U.lo + U.hi) / 2, (U.hi - U.lo) / 2
    orig = output_support(s.A, s.B, s.C, c0, np.diag(r0), cu, ru, T, steps)
    reach = {}
    for k in (5, 7):
        p = out[k]["proj"]
        red = p.reduced
        reach[k] = output_support(
            red.A, red.B, red.C, p.H @ c0, p.H @ np.diag(r0), cu, ru, T, steps
        )
    key = "sdp" if "sdp" in out[5] else "lyapunov"
    d5, d7 = out[5][key], out[7][key]
    bands = disk_bands(orig, reach[5], reach[7], d5, d7, gap=2 * d5)
    rng = np.random.default_rng(0)
    errors = {}
    for k in (5, 7):
        p = out[k]["proj"]
        errors[k] = max_output_error(
            (s.A, s.B, s.C), p.reduced.A, p.reduced.B, p.reduced.C, p.H, X0, U, T, rng
        )
    return {"precisions": out, "key": key, "bands": bands, "errors": errors}


# ----------------------------------------------------------------------------- TAC 8.2


def random_system(
    seed: int = 0, kind: str = "normal", n: int = 100, n_unstable: int = 6, stable_scale=1.0
):
    """A seeded 100-dimensional system in the spirit of TAC Sec. 8.2 (data generated here;
    the paper says only that the stable part "was chosen at random").

    Unstable part: 3 complex pairs, real parts in [0.02, 0.06], frequencies in [0.3, 1.5].
    Stable part (94 states), ``kind``:

    - ``"normal"``: 47 complex pairs with real parts uniform in [-2, -0.1] and frequencies
      uniform in [0, 2], as 2 x 2 rotation blocks (a normal matrix);
    - ``"gaussian"``: a Gaussian matrix R / sqrt(94) shifted by -(max Re eig + 0.1) I
      (non-normal: outputs can grow transiently before they decay).

    Mixed by a random orthogonal matrix. Output: a 2 x 100 Gaussian matrix / sqrt(100).
    Initial box: centre with unstable coordinates 1 and Gaussian stable coordinates times
    ``stable_scale`` (before mixing), half-width 0.02 in every original coordinate.
    Returns ``(A, C, X0)``."""
    rng = np.random.default_rng(seed)
    D = np.zeros((n, n))
    for i in range(n_unstable // 2):
        a, b = rng.uniform(0.02, 0.06), rng.uniform(0.3, 1.5)
        D[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = [[a, b], [-b, a]]
    ns = n - n_unstable
    if kind == "normal":
        for i in range(ns // 2):
            a, b = rng.uniform(-2.0, -0.1), rng.uniform(0.0, 2.0)
            j = n_unstable + 2 * i
            D[j : j + 2, j : j + 2] = [[a, b], [-b, a]]
    elif kind == "gaussian":
        R = rng.standard_normal((ns, ns)) / np.sqrt(ns)
        D[n_unstable:, n_unstable:] = R - (np.max(np.linalg.eigvals(R).real) + 0.1) * np.eye(ns)
    else:
        raise ValueError("kind must be 'normal' or 'gaussian'")
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ D @ Q.T
    C = rng.standard_normal((2, n)) / np.sqrt(n)
    centre = Q @ np.r_[np.ones(n_unstable), stable_scale * rng.standard_normal(ns)]
    X0 = Box(centre - 0.02, centre + 0.02)
    return A, C, X0


EPS_GRID = tuple(10.0 ** np.arange(-6, 1.5, 0.5))


def _closed(w, idx):
    """``idx`` completed by the conjugates of its complex eigenvalues (sorted indices)."""
    out = set(int(i) for i in idx)
    for i in list(out):
        if abs(w[i].imag) > 1e-12 * max(1.0, abs(w[i])):
            out.add(int(np.argmin(np.abs(w - np.conj(w[i])) + (np.arange(len(w)) == i))))
    return sorted(out)


def _right_basis(w, V, idx):
    """A real basis of the right invariant subspace of the eigenvalues ``idx`` (closed under
    conjugation): real and imaginary parts of the eigenvectors."""
    cols, done = [], set()
    for i in idx:
        if i in done:
            continue
        if abs(w[i].imag) > 1e-12 * max(1.0, abs(w[i])):
            cols += [V[:, i].real, V[:, i].imag]
            done.update({i, int(np.argmin(np.abs(w - np.conj(w[i])) + (np.arange(len(w)) == i)))})
        else:
            cols.append(V[:, i].real)
            done.add(i)
    return np.array(cols).T


def tac_precision(A, C, X0: Box, order: int, eps_grid=EPS_GRID):
    """Precision of the projection of x' = A x, y = C x on its ``order`` eigenvalues with the
    largest real part (a complex pair is kept whole, so the order may be one more), with
    paired initial states x2(0) = H x1(0).

    Let K be the kept modes, Vk and Vr real bases of the right invariant subspaces of K and of
    the other modes, and H (rows spanning the left eigenvectors of K) the spectral projection,
    so that H Vr = 0. The reduced system is x2' = A2 x2, A2 = H A H^+ (exact: H A = A2 H),
    with the output map C2 = C Vk (H Vk)^{-1}, so that C2 H x = C P x for the spectral
    projector P = Vk (H Vk)^{-1} H. (The paper's (5.1) takes C2 = C H^+; the two coincide
    when the invariant subspaces are orthogonal, e.g. for a normal A.) The output error is
    then y1 - y2 = C (I - P) x = C Vr b, where x = Vk a + Vr b and b' = A_r b (A Vr = Vr A_r):
    it evolves by the stable modes only (the unstable parts of the two systems are identical,
    hence exactly bisimilar; [girard2007constrained] Sec. 4.3). With CW = C Vr, the function
    V(b) = sqrt(b' M b), A_r' X + X A_r = -((CW)'(CW) + eps I), M = s X, s = lambda_max of
    X^{-1/2} (CW)'(CW) X^{-1/2}, is non-increasing and bounds ||C Vr b|| (Lyapunov-equation
    variant, [girard2007approximation] Sec. 8.2; every eps > 0 gives a valid function, the
    smallest precision over ``eps_grid`` is kept). The precision is the sup of V over the
    initial box (``max_quadratic_on_box``: a sound upper bound in 100 dimensions). Pairing
    x2(0) = H x1(0) gives an upper bound of the paper's game (Thm. 7.9 takes the infimum over
    the initial set of the approximation). Floating-point rounding is not certified. Returns
    ``(delta, H, A2, C2)``."""
    w, V = np.linalg.eig(A)
    K = _closed(w, np.argsort(-w.real)[:order])
    R = [i for i in range(len(w)) if i not in set(K)]
    H = spectral_projection(A, K)
    Vk, Vr = _right_basis(w, V, K), _right_basis(w, V, R)
    A2 = H @ A @ np.linalg.pinv(H)
    C2 = C @ Vk @ np.linalg.inv(H @ Vk)
    T = np.c_[Vk, Vr]
    Lz = np.linalg.inv(T)[Vk.shape[1] :]  # b(0) = Lz x(0)
    Ar = Lz @ A @ Vr
    CW = C @ Vr
    best = np.inf
    for eps in eps_grid:
        X = solve_continuous_lyapunov(Ar.T, -(CW.T @ CW + eps * np.eye(Ar.shape[0])))
        X = (X + X.T) / 2
        lx, vx = np.linalg.eigh(X)
        if lx[0] <= 0:
            continue
        Xmh = vx @ np.diag(lx**-0.5) @ vx.T
        s = float(np.max(np.linalg.eigvalsh(Xmh @ CW.T @ CW @ Xmh)))
        val, _exact = max_quadratic_on_box(Lz.T @ (s * X) @ Lz, X0)
        best = min(best, val)
    return float(np.sqrt(best)), H, A2, C2


def tac_8_2(
    seed: int = 0, kind: str = "normal", T: float = 10.0, steps: int = 1000, stable_scale=1.0
):
    """Item 2: precisions (C2), unsafe-disk bands (C3) and simulated errors (C4)."""
    A, C, X0 = random_system(seed, kind, stable_scale=stable_scale)
    n = A.shape[0]
    c0, r0 = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    B0 = np.zeros((n, 1))
    zero = np.zeros(1)
    orig = output_support(A, B0, C, c0, np.diag(r0), zero, zero, T, steps)
    res = {}
    for k in (6, 10):
        delta, H, A2, C2 = tac_precision(A, C, X0, k)
        reach = output_support(
            A2, np.zeros((H.shape[0], 1)), C2, H @ c0, H @ np.diag(r0), zero, zero, T, steps
        )
        err = max_output_error(
            (A, B0, C),
            A2,
            np.zeros((H.shape[0], 1)),
            C2,
            H,
            X0,
            Box([0.0], [0.0]),
            T,
            np.random.default_rng(seed),
        )
        res[k] = {"delta": delta, "order": H.shape[0], "reach": reach, "error": err}
    bands = disk_bands(
        orig,
        res[6]["reach"],
        res[10]["reach"],
        res[6]["delta"],
        res[10]["delta"],
        gap=2 * res[6]["delta"],
    )
    hu = np.max(orig[1], axis=0)  # support of the union over the horizon
    width = float(np.max(hu + np.roll(hu, len(hu) // 2)))  # its largest width
    return {"res": res, "bands": bands, "reach_width": width}


# ----------------------------------------------------------------------------- report


def _bands_line(b):
    ok = b[:, 1] > np.maximum(b[:, 0], 0)
    lo = np.maximum(b[ok, 0], 0)
    return int(ok.sum()), lo, b[ok, 1]


def main(quick: bool = False):
    """Print the checks of the module docstring."""
    print("Girard and Pappas 2007, safety examples rerun with data generated here\n")
    r = automatica_6_1(sdp=not quick)
    p = r["precisions"]
    print("1. Automatica Sec. 6.1 (printed system; projections and unsafe disk generated)")
    for k in (5, 7):
        sdp_txt = f", SDP {p[k]['sdp']:.3f}" if "sdp" in p[k] else ""
        print(
            f"  dimension {k}: Lyapunov {p[k]['lyapunov']:.3f}{sdp_txt}  "
            f"(paper with its projections: {PAPER_6_1[k]})"
        )
    if "sdp" in p[5]:
        print(
            f"  C1 SDP much smaller than Lyapunov: ratio {p[5]['sdp'] / p[5]['lyapunov']:.2f} "
            f"(dim 5), {p[7]['sdp'] / p[7]['lyapunov']:.2f} (dim 7)"
        )
    k = r["key"]
    print(f"  C2 dim 7 vs dim 5 ({k}): {p[7][k]:.3f} vs {p[5][k]:.3f}")
    cnt, lo, hi = _bands_line(r["bands"])
    print(
        f"  C3 unsafe disks ({k} precisions): at {cnt} of {N_CENTRES} centres some radius is "
        "certified by dim 7 and not by dim 5;"
    )
    if cnt:
        print(
            f"     radii from {np.min(lo):.2f}-{np.max(lo):.2f} up to {np.min(hi):.2f}-"
            f"{np.max(hi):.2f}; dim 5 certifies radii below "
            f"{np.min(r['bands'][:, 2]):.2f}-{np.max(r['bands'][:, 2]):.2f}"
        )
    e, d = r["errors"], {k: p[k]["lyapunov"] for k in (5, 7)}
    print(
        f"  C4 simulated max output error: dim 5 {e[5]:.3f} <= {d[5]:.3f}, "
        f"dim 7 {e[7]:.3f} <= {d[7]:.3f} (Lyapunov precisions)"
    )
    print("\n2. TAC Sec. 8.2 (systems generated: 100 states, 6 unstable, 2 outputs; seeds 0-4)")
    print(
        "  scale  kind      seed  dims   precision (6 / 10)  sim. max error (6 / 10)  width"
        "   band (radius / width)"
    )
    rows = tac_sweep(quick=quick)
    for row in rows:
        band = f"{row['band_lo']:.2f}-{row['band_hi']:.2f}" if row["band"] else "none"
        print(
            f"  {row['scale']:5.1f}  {row['kind']:9s} {row['seed']:4d}  6/{row['order10']:<2d}"
            f"  {row['delta6']:7.3f} / {row['delta10']:7.3f}   {row['err6']:7.3f} /"
            f" {row['err10']:7.3f}     {row['width']:6.3f}   {band}"
        )
    print(
        "  (scale: size of the stable part of the initial centre; band: unsafe radii proved "
        "safe by the 10-dimensional approximation and not by the 6-dimensional one, in units "
        "of the width of the reach set over the horizon; Fig. 1 has an unsafe disk smaller "
        "than the reach set)"
    )
    for scale in sorted({r["scale"] for r in rows}, reverse=True):
        for kind in ("normal", "gaussian"):
            sel = [r for r in rows if r["scale"] == scale and r["kind"] == kind]
            fig1 = sum(r["band"] and r["band_lo"] < 1.0 for r in sel)
            ok = all(r["err6"] <= r["delta6"] and r["err10"] <= r["delta10"] for r in sel)
            print(
                f"  scale {scale:.1f}, {kind}: bound holds on all: {'yes' if ok else 'NO'}; "
                f"Fig. 1 situation (band with radius below the width) on {fig1} of {len(sel)}"
            )


def tac_sweep(
    seeds=range(5), kinds=("normal", "gaussian"), scales=(1.0, 0.1, 0.0), quick: bool = False
):
    """Item 2 over generated systems: one summary row per (scale of the stable part of the
    initial centre, kind, seed)."""
    rows = []
    for scale, kind, seed in itertools.product(scales, kinds, seeds):
        t = tac_8_2(seed, kind, steps=300 if quick else 1000, stable_scale=scale)
        b = t["bands"]
        ok = b[:, 1] > np.maximum(b[:, 0], 0)
        width = t["reach_width"]
        r6, r10 = t["res"][6], t["res"][10]
        lo = float(np.min(np.maximum(b[ok, 0], 0)) / width) if ok.any() else np.nan
        hi = float(np.max(b[ok, 1]) / width) if ok.any() else np.nan
        rows.append(
            {
                "scale": scale,
                "kind": kind,
                "seed": seed,
                "order10": r10["order"],
                "delta6": r6["delta"],
                "delta10": r10["delta"],
                "err6": r6["error"],
                "err10": r10["error"],
                "width": width,
                "band": bool(ok.any()),
                "band_lo": lo,
                "band_hi": hi,
            }
        )
    return rows


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
