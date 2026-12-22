"""Data-driven reachability of Lipschitz nonlinear systems (Alanwar, Koch, Allgöwer and
Johansson, IEEE TAC 68(5), 2023; roadmap M3.3), Sec. V-B: Algorithm 6, with a corrected margin.

The system is unknown, with process noise in a known zonotope,

.. math:: x(k+1) = f(x(k), u(k)) + w(k), \\qquad w(k) \\in \\mathcal{Z}_w,

([alanwar2023datadriven], eq. (52)). At every step the method fits one affine model
:math:`M' = [M'_0\\ M'_z]` to all data by least squares around a point :math:`z^\\star = (x^\\star,
u^\\star)` (Alg. 6, line 4), bounds its error at the data points by the range
:math:`[\\underline{l}, \\overline{l}]` of the residuals (lines 5-7), and adds a margin
:math:`\\mathcal{Z}_\\epsilon` for the points between the data:

.. math:: \\mathcal{R}_{k+1} = M' (1 \\times (\\mathcal{R}_k - x^\\star) \\times (\\mathcal{U}_k -
    u^\\star)) + \\mathcal{Z}_w + [\\underline{l}, \\overline{l}] - \\mathcal{Z}_w +
    \\mathcal{Z}_\\epsilon .

**The printed margin is too small.** With :math:`\\delta` the covering radius of the data and
:math:`L_i` a Lipschitz constant of output i, the paper prints the half-widths :math:`L_i \\delta /
2`. Its proof moves from a point z to the nearest data point :math:`z_j`, which costs (i)
:math:`|f_i(z) - f_i(z_j)| \\le L_i \\delta`, not half of it, and (ii) the change
:math:`M'_z (z - z_j)` of the affine model, which the proof leaves out. Theorem 5 is false with
the printed margin, and still false with :math:`L_i \\delta` (the margin of the 2021 conference
paper ``alanwar2021matrix``): two counterexamples are in the theory register, R-0099. The
margin used here bounds the change of the *residual* :math:`f - M'`,

- ``margin="lipschitz"``: :math:`(L_i + \\|M'_{z,i}\\|_2)\\, \\delta`, from the paper's knowledge;
- ``margin="jacobian"``: :math:`\\max_z \\min_j \\sum_q s_{iq} |z_q - z_{j,q}|` with
  :math:`s_{iq} = \\max_{J \\in [J_{lo}, J_{hi}]_{iq}} |J - M'_{iq}|`, from bounds on the partial
  derivatives (the knowledge of the bounded-derivative method, ``makdesi2024datadriven``);
- ``margin="printed"``: :math:`L_i \\delta / 2`, for the reproduction only: no guarantee.

:func:`covering_radius` computes a certified upper bound of :math:`\\delta` on a box. The
estimate of the paper's Remark 9 (:func:`nearest_neighbour_radius`) looks only at the distances
between data points and can be far too small.
"""

from __future__ import annotations

import time

import numpy as np

from ..core import (
    Assumption,
    Citation,
    Guarantee,
    ReachSetInclusion,
    Zonotope,
)
from .matrix_zonotope_reachability import (
    SOURCE,
    DataDrivenReach,
    _as_set,
    _describe,
    _input_set,
    _reduce,
    data_columns,
    noise_zonotope,
    right_inverse,
)

__all__ = [
    "MARGINS",
    "covering_radius",
    "nearest_neighbour_radius",
    "local_affine_model",
    "residual_zonotope",
    "lipschitz_reachable_sets",
]

MARGINS = ("lipschitz", "jacobian", "printed")

#: distances held at once by :func:`covering_radius` (about 80 MB)
_CHUNK = 10_000_000


# ----------------------------------------------------------------------------- covering


def covering_radius(points, lo, hi, *, weights=None, norm=2, cells: int = 20_000) -> float:
    """A certified upper bound of the covering radius :math:`\\max_{z \\in [lo, hi]} \\min_j
    \\|\\mathrm{diag}(s) (z - z_j)\\|` of the ``points`` :math:`z_j` (rows) on a box
    ([alanwar2023datadriven], Sec. V-B: every z in the set has a data point within
    :math:`\\delta`).

    The box is cut into about ``cells`` cells; on a cell with centre c and radius r the distance
    to :math:`z_j` is at most :math:`\\| s (|c - z_j| + r) \\|`, and the smallest of these over j
    bounds the distance of every point of the cell to its nearest data point [elementary]. The
    bound decreases to the covering radius as the cells shrink. ``weights``: :math:`s \\ge 0`
    (default 1); ``norm``: 2 or 1. Axes of width 0 are not cut."""
    if norm not in (1, 2):
        raise ValueError("norm must be 1 or 2")
    P = np.atleast_2d(np.asarray(points, float))
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    n = lo.size
    if len(P) == 0:
        return float("inf")
    if P.shape[1] != n or hi.size != n or np.any(lo > hi):
        raise ValueError(f"points must have {n} columns and lo <= hi")
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("points, lo and hi must be finite")
    s = np.ones(n) if weights is None else np.asarray(weights, float).reshape(-1)
    if s.size != n or not np.all(np.isfinite(s)) or np.any(s < 0):
        raise ValueError(f"weights must be {n} finite numbers >= 0")
    P, lo, hi = P * s, lo * s, hi * s
    width = hi - lo
    k = np.ones(n, int)
    axes = np.flatnonzero(width > 0)
    while axes.size:  # cells close to cubes in the scaled coordinates, at most ``cells`` of them
        side = np.exp((np.log(width[axes]).sum() - np.log(max(1, cells))) / axes.size)
        thin = width[axes] < side  # an axis thinner than a cell is not cut
        if not np.any(thin):
            k[axes] = np.floor(width[axes] / side).astype(int)
            break
        axes = axes[~thin]
    r = width / (2 * k)
    grid = [lo[i] + r[i] * (2 * np.arange(k[i]) + 1) for i in range(n)]
    C = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, n)
    worst = 0.0
    step = max(1, _CHUNK // (len(P) * n))
    for a in range(0, len(C), step):
        D = np.abs(C[a : a + step, None, :] - P[None]) + r
        d = D.sum(axis=2) if norm == 1 else np.sqrt((D**2).sum(axis=2))
        worst = max(worst, float(d.min(axis=1).max()))
    return worst


def nearest_neighbour_radius(points) -> float:
    """The estimate :math:`\\hat\\delta = \\max_i \\min_{j \\ne i} \\|z_i - z_j\\|` of the covering
    radius ([alanwar2023datadriven], Remark 9). It sees only the distances between data points,
    so it is no upper bound: two tight clusters far apart give almost 0. Use
    :func:`covering_radius` for a guarantee."""
    from scipy.spatial import cKDTree

    P = np.atleast_2d(np.asarray(points, float))
    if len(P) < 2:
        raise ValueError("at least two points are needed")
    return float(cKDTree(P).query(P, k=2)[0][:, 1].max())


# ----------------------------------------------------------------------------- one step


def local_affine_model(Xm, Um, Xp, noise_center, x_star, u_star):
    """The least-squares affine model around :math:`z^\\star` and its residuals
    ([alanwar2023datadriven], Alg. 6, lines 4-6): ``(M, residuals)`` with
    :math:`M' = (X_+ - C_{\\mathcal{M}_w}) [1;\\ X_- - x^\\star;\\ U_- - u^\\star]^\\dagger`, of
    shape ``(n_x, 1 + n_x + n_u)``, and the residuals :math:`X_+ - M' [1; X_- - x^\\star; U_- -
    u^\\star]` of shape ``(n_x, T)``. Data as columns
    (:func:`~ddma.methods.matrix_zonotope_reachability.data_columns`)."""
    H = np.vstack([np.ones(Xm.shape[1]), Xm - x_star[:, None], Um - u_star[:, None]])
    H_inv = right_inverse(H, name="[1; X_- - x*; U_- - u*]", rows="1 + n_x + n_u")
    M = (Xp - np.asarray(noise_center, float)[:, None]) @ H_inv
    return M, Xp - M @ H


def residual_zonotope(residuals, W: Zonotope) -> Zonotope:
    """:math:`\\mathcal{Z}_L = [\\underline{l}, \\overline{l}] - \\mathcal{Z}_w`
    ([alanwar2023datadriven], Alg. 6, lines 5-7): the box of the residuals plus the reflected
    noise set (a Minkowski sum). It contains :math:`f(z_j) - M'[1; z_j - z^\\star]` for every data
    point."""
    lo, hi = residuals.min(axis=1), residuals.max(axis=1)
    r = (hi - lo) / 2
    return Zonotope(
        (lo + hi) / 2 - W.center, np.hstack([np.diag(r)[:, r > 0], -np.asarray(W.generators)])
    )


def _margin(kind, points, lo, hi, M, L, J, cells, delta=None):
    """Half-widths of :math:`\\mathcal{Z}_\\epsilon` and the covering radius (or None)."""
    A = M[:, 1:]
    if kind == "jacobian":
        s = np.maximum(np.abs(J[0] - A), np.abs(J[1] - A))
        e = [covering_radius(points, lo, hi, weights=si, norm=1, cells=cells) for si in s]
        return np.array(e), None
    if kind == "printed" and delta is not None:
        return L * delta / 2, delta
    delta = covering_radius(points, lo, hi, cells=cells)
    if kind == "printed":
        return L * delta / 2, delta
    return (L + np.linalg.norm(A, axis=1)) * delta, delta


def _guarantee(steps, W, margin, L, J, domain) -> Guarantee:
    box = None if domain is None else {"lo": domain[0].tolist(), "hi": domain[1].tolist()}
    if margin == "jacobian":
        know = Assumption(
            name="jacobian_bounds",
            statement="every partial derivative of f lies between J_lo and J_hi on the domain",
            certified=False,
            parameters={"J_lo": J[0].tolist(), "J_hi": J[1].tolist(), "domain": box},
            source=Citation("makdesi2024datadriven", "bounded partial derivatives"),
        )
    else:
        know = Assumption(
            name="lipschitz_constants",
            statement="|f_i(z) - f_i(z')| <= L_i |z - z'|_2 for z, z' = (x, u) in the domain",
            certified=False,
            parameters={"L": L.tolist(), "domain": box},
            source=Citation(SOURCE, "Assumption 2, Remark 9 (one constant per output)"),
        )
    return Guarantee(
        ReachSetInclusion(horizon=int(steps)),
        assumptions=(
            know,
            Assumption(
                name="disturbance_bounds",
                statement="x(k+1) = f(x(k), u(k)) + w(k) with w(k) in Z_w for every step of the "
                "data and of the analysis",
                parameters=_describe(W),
                source=Citation(SOURCE, "eq. (52)"),
            ),
        ),
        sources=(Citation(SOURCE, "Alg. 6 and Thm. 5, with a corrected margin"),),
        results=("R-0099",),
        note="the covering radius of the data is computed (upper bound), and every set and data "
        "point used was checked to lie in the domain; floating point, not outward-rounded",
    )


def lipschitz_reachable_sets(
    data,
    X0,
    U,
    W,
    steps: int,
    *,
    lipschitz=None,
    jacobian=None,
    domain=None,
    margin: str | None = None,
    delta: float | None = None,
    inputs=None,
    successors=None,
    near: float | None = None,
    cells: int = 20_000,
    order=None,
    method: str = "girard",
) -> DataDrivenReach:
    """Reachable sets of an unknown Lipschitz system from data ([alanwar2023datadriven], Alg. 6,
    with the margin corrected; R-0099).

    ``data``, ``inputs``, ``successors``, ``U``, ``W``, ``order``, ``method``: as in
    :func:`~ddma.methods.matrix_zonotope_reachability.reachable_sets` and
    :func:`~ddma.methods.matrix_zonotope_reachability.consistent_models`.

    - ``lipschitz``: one constant or one per output, for the 2-norm on z = (x, u);
      ``jacobian``: ``(J_lo, J_hi)``, each (n_x, n_x + n_u). Give the one the ``margin`` needs
      (default: "jacobian" when given, else "lipschitz").
    - ``domain``: ``(lo, hi)`` in z where that knowledge holds (a box; ``None``: everywhere).
      Data outside it are not used, and a set that leaves it stops the computation with
      ``ValueError``.
    - ``near``: use, at each step, only the data within ``near`` times the width of the box hull
      of :math:`\\mathcal{R}_k \\times \\mathcal{U}_k` around it, for the model and for the
      residuals (Remark 9 allows local information; valid for any subset of the data, R-0099).
      Axes on which that hull has width 0 do not restrict the data. ``None``: all data, as
      printed.
    - ``delta``: the covering radius to use with ``margin="printed"`` instead of the computed
      bound (the paper's estimate, :func:`nearest_neighbour_radius`; reproduction only).
    - ``cells``: cells of :func:`covering_radius`.

    The linearisation points are the centres of :math:`\\mathcal{R}_k` and :math:`\\mathcal{U}_k`
    (Remark 11). ``info["steps"]`` lists per step the model, the residual range, the margin, the
    covering radius and the number of data used. With ``margin="printed"`` the result has no
    guarantee: Theorem 5 is false with that margin."""
    Xm, Um, Xp = data_columns(data, inputs, successors)
    n, m = Xm.shape[0], Um.shape[0]
    if int(steps) < 0:
        raise ValueError("steps must be >= 0")
    if margin is None:
        margin = "jacobian" if jacobian is not None else "lipschitz"
    if margin not in MARGINS:
        raise ValueError(f"margin must be one of {MARGINS}")
    if delta is not None and (margin != "printed" or not delta >= 0):
        raise ValueError("delta >= 0 can be given with margin 'printed' only")
    L = J = None
    if margin == "jacobian":
        if jacobian is None:
            raise ValueError("margin 'jacobian' needs jacobian=(J_lo, J_hi)")
        J = tuple(np.atleast_2d(np.asarray(a, float)) for a in jacobian)
        if any(a.shape != (n, n + m) or not np.all(np.isfinite(a)) for a in J) or np.any(
            J[0] > J[1]
        ):
            raise ValueError(f"J_lo <= J_hi must be finite, of shape {(n, n + m)}")
    else:
        if lipschitz is None:
            raise ValueError(f"margin {margin!r} needs lipschitz")
        L = np.broadcast_to(np.asarray(lipschitz, float), (n,)).copy()
        if np.any(L < 0) or not np.all(np.isfinite(L)):
            raise ValueError("lipschitz must be finite and >= 0")
    if near is not None and near < 0:
        raise ValueError("near must be >= 0")
    Zw = noise_zonotope(W, n)
    Z = np.vstack([Xm, Um])
    if domain is not None:
        domain = tuple(np.asarray(a, float).reshape(-1) for a in domain)
        if any(a.size != n + m for a in domain):
            raise ValueError(f"domain must be a box in dimension {n + m}")
        keep = np.all((Z.T >= domain[0]) & (Z.T <= domain[1]), axis=1)
        Xm, Um, Xp, Z = Xm[:, keep], Um[:, keep], Xp[:, keep], Z[:, keep]
    R = _as_set(X0)
    if not isinstance(R, Zonotope):
        raise ValueError("X0 must be a zonotope or a box")
    sets, log = [R], []
    t0 = time.perf_counter()
    for k in range(int(steps)):
        R, Uk = sets[-1], _input_set(U, k)
        if not isinstance(Uk, Zonotope):
            raise ValueError("U must be a zonotope, a box or a point")
        bx, bu = R.box_hull(), Uk.box_hull()
        lo, hi = np.r_[bx.lo, bu.lo], np.r_[bx.hi, bu.hi]
        if domain is not None:
            # the hull of a zonotope is centre -+ radius: rounding may push it past an equal bound
            tol = 1e-12 * np.maximum(1.0, np.maximum(np.abs(domain[0]), np.abs(domain[1])))
            if np.any(lo < domain[0] - tol) or np.any(hi > domain[1] + tol):
                raise ValueError(
                    f"the set of step {k} leaves the domain on which f is known to be Lipschitz"
                )
            lo, hi = np.clip(lo, *domain), np.clip(hi, *domain)
        use = np.ones(Z.shape[1], bool)
        if near is not None:
            pad = np.where(hi > lo, near * (hi - lo), np.inf)
            use = np.all((Z.T >= lo - pad) & (Z.T <= hi + pad), axis=1)
            if use.sum() < 1 + n + m:
                raise ValueError(
                    f"only {int(use.sum())} transitions lie within near = {near} of the set of "
                    f"step {k}, and the affine model needs at least {1 + n + m}: raise near"
                )
        x_star, u_star = np.asarray(R.center, float), np.asarray(Uk.center, float)
        M, res = local_affine_model(Xm[:, use], Um[:, use], Xp[:, use], Zw.center, x_star, u_star)
        eps, radius = _margin(margin, Z[:, use].T, lo, hi, M, L, J, cells, delta)
        # with "jacobian" each output may use its own nearest data point, so the noise of
        # different transitions mixes over the outputs: only its box bounds it (R-0099)
        Zw_res = Zonotope.from_box(Zw.box_hull()) if margin == "jacobian" else Zw
        centred = R.translate(-x_star).cartesian_product(Uk.translate(-u_star))
        nxt = (
            centred.linear_map(M[:, 1:])
            .translate(M[:, 0])
            .minkowski_sum(Zw)
            .minkowski_sum(residual_zonotope(res, Zw_res))
            .minkowski_sum(Zonotope(np.zeros(n), np.diag(eps)[:, eps > 0]))
        )
        sets.append(_reduce(nxt, order, method))
        log.append(
            {
                "model": M,
                "residuals": (res.min(axis=1), res.max(axis=1)),
                "margin": eps,
                "covering_radius": radius,
                "n_data": int(use.sum()),
            }
        )
    return DataDrivenReach(
        sets,
        None,
        guarantee=None if margin == "printed" else _guarantee(steps, Zw, margin, L, J, domain),
        info={
            "order": order,
            "method": method,
            "algorithm": "6",
            "margin": margin,
            "steps": log,
            "seconds": time.perf_counter() - t0,
        },
    )
