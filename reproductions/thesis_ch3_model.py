"""Thesis, Chapter 3: the bounded-derivative over-approximation with a KNOWN map (model-based
parent of the data-driven approaches 4 and 5), on the example of Section 3.4.

F(z) = cos z1 + 0.5 cos z2 + d,  d in [-0.1, 0.1],  z in [-pi, pi]^2,
derivative bounds  df/dz1 in [-1, 1],  df/dz2 in [-0.5, 0.5],
partition of the TAC experiments, K1 = K2 = 50, c = 0.01 (51 x 51 cells).

The source reports only data-driven results (Figs. 3.6 and 3.9: mu against the number of
data and of cells). Evaluating f exactly at the vertices of every cell is the limit of
those experiments (dense, noise-free data at the vertices; see docs/methods/
makdesi2023bounded.md), so this script reports

- mu of ddma.methods.jacobian_image (vertex values with final "vertices" = eqs. (3.26)-(3.27) and
  "lp" = eqs. (3.24)-(3.25); and "3 points": 3 evaluation points per axis, Prop. 10 with
  that data set) on the 51 x 51 partition and for the cell counts of Fig. 3.9;
- mu of the data-driven approaches 4 ("growth") and 5 ("lin_growth") on the same partition
  for 10^3 ... 10^5 noisy data points (one data set each), which must stay above the model
  value (the reference run at 10^7 points, reproductions/expected/thesis_ch3.txt, has
  mu = 2.305 and 1.966);
- soundness on 200,000 random points.

mu = sum_q vol(q) (width of the bound on q) / (vol(Z) * 2 * 0.1), the criterion of the
TAC paper / thesis eq. (2.21) used by reproductions/thesis_ch3.py.

Run:  python reproductions/thesis_ch3_model.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import RESULTS, cell_volumes, save, tac_partition

from ddma import BoundedDerivativeModel
from ddma.methods.jacobian_image import JacobianBoundImage

LO, HI, WB = -np.pi, np.pi, 0.1
J_LO, J_HI = np.array([[-1.0, -0.5]]), np.array([[1.0, 0.5]])
FIG39_K = [5, 10, 15, 20, 25, 30, 35, 40, 45, 49]


def f(x, u):
    """The known map, with x = z1 and u = z2 (input boxes carry the second coordinate)."""
    return np.cos(x) + 0.5 * np.cos(u)


#: the variants reported: (final step, evaluation points per axis); 2 points = the vertices
#: (the thesis' eqs. (3.26)-(3.27) and (3.24)-(3.25) with exact vertex values); 3 adds the
#: edge midpoints and the centre (Prop. 10 for that data set)
VARIANTS = {"vertices": ("vertices", 2), "lp": ("lp", 2), "3 points": ("vertices", 3)}


def model_bounds(K, variant):
    """Bounds of F on every cell of the TAC partition with K + 1 cells per axis."""
    final, pts = VARIANTS[variant]
    P = tac_partition([LO, LO], [HI, HI], K, 0.01)
    im = JacobianBoundImage(
        f, J_LO[:, :1], J_HI[:, :1], J_LO[:, 1:], J_HI[:, 1:], -WB, WB, final=final,
        points_per_axis=pts,
    )  # fmt: skip
    lo, hi = P.cell_bounds(P.all_indices())
    ylo, yhi = im.box_image(lo[:, :1], hi[:, :1], lo[:, 1:], hi[:, 1:])
    return P, ylo[:, 0].reshape(P.shape), yhi[:, 0].reshape(P.shape)


def data_bounds(K, method, Z, Y):
    P = tac_partition([LO, LO], [HI, HI], K, 0.01)
    M = BoundedDerivativeModel.from_data(
        Z[:, :1], Z[:, 1:], Y, P, J_LO[:, :1], J_HI[:, :1], J_LO[:, 1:], J_HI[:, 1:],
        -WB, WB, method=method,
    )  # fmt: skip
    idx = P.all_indices()
    lo, hi = P.cell_bounds(idx)
    blo, bhi = M.successor_bounds(idx, lo[:, :1], hi[:, :1], lo[:, 1:], hi[:, 1:])
    return P, blo[:, 0].reshape(P.shape), bhi[:, 0].reshape(P.shape)


def mu(P, lo, hi):
    width = hi - lo
    ok = np.isfinite(width)
    vol = cell_volumes(P)
    return float((vol[ok] * width[ok]).sum() / (vol[ok].sum() * 2 * WB))


def sound(P, lo, hi, rng, n=200_000):
    z = rng.uniform(LO, HI, (n, 2))
    q = tuple(P.locate(z).T)
    F = f(z[:, 0], z[:, 1])
    return bool(np.all((lo[q] <= F - WB) & (F + WB <= hi[q])))


def main():
    rng = np.random.default_rng(0)
    out = {}
    print("Thesis Sec. 3.4 example with the map known (51 x 51 cells)")
    for v in VARIANTS:
        P, lo, hi = model_bounds(50, v)
        out[v] = {"mu": mu(P, lo, hi), "sound": sound(P, lo, hi, rng)}
        print(f"  model, {v:9s} mu = {out[v]['mu']:.3f}   sound: {out[v]['sound']}")
    out["data"] = {}
    for m, final in (("growth", "vertices"), ("lin_growth", "lp")):
        mus = []
        for e in (3, 4, 5):
            Z = rng.uniform(LO, HI, (10**e, 2))
            Y = (f(Z[:, 0], Z[:, 1]) + rng.uniform(-WB, WB, 10**e))[:, None]
            mus.append(mu(*data_bounds(50, m, Z, Y)))
        out["data"][m] = mus
        above = all(x >= out[final]["mu"] - 1e-9 for x in mus)
        print(f"  data, {m:10s} mu at 10^3, 10^4, 10^5 points = "
              + ", ".join(f"{x:.3f}" for x in mus)
              + f"   (10^7 reference run: {2.305 if m == 'growth' else 1.966})"
              + f"   above the model value: {above}")  # fmt: skip
    out["fig3_9_cells"] = [(K + 1) ** 2 for K in FIG39_K]
    out["fig3_9"] = {v: [mu(*model_bounds(K, v)) for K in FIG39_K] for v in VARIANTS}
    print("  model mu vs number of cells (Fig. 3.9 counts):")
    for v in VARIANTS:
        print(f"    {v:9s}" + " ".join(f"{x:.3f}" for x in out["fig3_9"][v]))

    fig, ax = plt.subplots(figsize=(6, 4))
    for v, style in zip(VARIANTS, ("o-", "s-", "^-")):
        ax.plot(out["fig3_9_cells"], out["fig3_9"][v], style, ms=3, label=f"model, {v}")
    ax.set(xlabel="number of cells", ylabel=r"$\mu$",
           title="Thesis Sec. 3.4 example, map known: conservatism vs cells")  # fmt: skip
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "thesis_ch3_model.png", dpi=150)
    plt.close(fig)
    save("thesis_ch3_model", out)


if __name__ == "__main__":
    main()
