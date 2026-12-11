"""Write reference_embedding.json: interval arithmetic, inclusion functions, embedding systems
and the embedding grid abstraction (ddma.numerics.interval, ddma.methods.embedding).

Run from the repository root:  python matlab/tests/make_reference_embedding.py
run_embedding_tests.m computes the same with ddma.Interval, ddma.natural_inclusion,
ddma.jacobian_inclusion, ddma.mixed_jacobian_inclusion, ddma.linear_feedback_inclusion,
ddma.decomposition_inclusion, ddma.jacobian_bound_inclusion, ddma.embedding_system and
ddma.build_embedding_abstraction, and compares them with these values. Cell arrays are
written in MATLAB's column-major order.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np

from ddma import RectangularPartition, safety
from ddma.core import Box
from ddma.methods.embedding import (
    EmbeddingSystem,
    LinearFeedbackInclusion,
    build_embedding_abstraction,
    decomposition_inclusion,
    jacobian_bound_inclusion,
    jacobian_inclusion,
    mixed_jacobian_inclusion,
    natural_inclusion,
)
from ddma.methods.jacobian_image import JacobianBoundImage
from ddma.methods.mixed_monotone import sign_stable_decomposition
from ddma.numerics.interval import Interval

ROOT = Path(__file__).resolve().parents[2]


def _repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        return importlib.import_module("adhs2024_immrax")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def to_matlab_order(arr, shape):
    """Reorder the leading (cell) axis from C order to column-major order."""
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(arr)[perm]


def toy_f(x, u, w):
    """The toy system of tests/test_embedding.py."""
    return np.stack([0.9 * x[:, 0] + 0.1 * np.sin(x[:, 1]) + 0.1 * u[:, 0],
                     0.8 * x[:, 1] - 0.1 * x[:, 0] ** 2 + w[:, 0]], axis=1)  # fmt: skip


def toy_jac(x, u, w):
    """Its Jacobian in (x1, x2, u, w)."""
    z = 0 * x[:, 0]
    r1 = np.stack([z + 0.9, 0.1 * np.cos(x[:, 1]), z + 0.1, z], axis=1)
    r2 = np.stack([-0.2 * x[:, 0], z + 0.8, z, z + 1.0], axis=1)
    return np.stack([r1, r2], axis=1)


def pair(lo, hi):
    """Plain lists of a pair of arrays."""
    return {"lo": np.asarray(lo).tolist(), "hi": np.asarray(hi).tolist()}


def interval_cases() -> dict:
    a, b = Interval([-1.0, 0.5], [2.0, 1.5]), Interval([0.2, -3.0], [0.7, -1.0])
    g = np.sin(a) * b + np.exp(a / 3) - b**2 + np.cos(a * b) + np.tanh(b) - np.abs(a)
    x = Interval([1.0, 2.0], [2.0, 3.0])
    A = Interval(np.arange(4.0).reshape(2, 2))
    M = Interval([[1.0, -2.0], [0.5, 0.0]], [[2.0, -1.0], [1.5, 3.0]])
    v = Interval([-1.0, 2.0], [1.0, 4.0])
    t = np.linspace(-7.0, 7.0, 15)
    trig = Interval(t, t + np.linspace(0.1, 6.5, 15))
    p = Interval([-2.0, -1.0, 0.5, -3.0], [1.0, 2.0, 2.0, -0.5])
    q = Interval([0.5, 1.0, 0.25], [2.0, 4.0, 9.0])
    return {
        "g": pair(g.lo, g.hi),
        "xx": pair((x @ x).lo, (x @ x).hi),
        "xA": pair((x @ A).lo, (x @ A).hi),
        "Mv": pair((M @ v).lo, (M @ v).hi),
        "trig_lo": trig.lo.tolist(),
        "trig_hi": trig.hi.tolist(),
        "sin": pair(np.sin(trig).lo, np.sin(trig).hi),
        "cos": pair(np.cos(trig).lo, np.cos(trig).hi),
        "atan": pair(np.arctan(trig).lo, np.arctan(trig).hi),
        "p_lo": p.lo.tolist(),
        "p_hi": p.hi.tolist(),
        "p2": pair((p**2).lo, (p**2).hi),
        "p3": pair((p**3).lo, (p**3).hi),
        "pm2": pair((p**-2).lo, (p**-2).hi),
        "recip": pair((1.0 / p).lo, (1.0 / p).hi),
        "abs": pair(np.abs(p).lo, np.abs(p).hi),
        "q_lo": q.lo.tolist(),
        "q_hi": q.hi.tolist(),
        "q_half": pair((q**0.5).lo, (q**0.5).hi),
        "q_mhalf": pair((q**-0.5).lo, (q**-0.5).hi),
        "q_log": pair(np.log(q).lo, np.log(q).hi),
        "q_sqrt": pair(np.sqrt(q).lo, np.sqrt(q).hi),
    }


def embedding_cases(repro) -> dict:
    out = {}
    # Example 8 (Table 1), code and printed functions
    for which in ("code", "printed"):
        t = repro.table1(which)
        out[f"table1_{which}"] = {k: pair(v[0], v[1]) for k, v in t.items()}
    # toy system: DT successors with natural, jacobian, mixed jacobian (two orders)
    X, U, W = Box([-1.0, -1.0], [1.0, 1.0]), Box([-0.5], [0.5]), Box([-0.05], [0.05])
    lo = np.array([[-0.3, 0.1], [0.0, -0.5], [-0.9, -0.9]])
    hi = np.array([[0.2, 0.4], [0.5, 0.5], [-0.8, 0.9]])
    ulo, uhi = np.array([[-0.2], [0.0], [0.3]]), np.array([[0.1], [0.0], [0.5]])
    out["toy_lo"], out["toy_hi"] = lo.tolist(), hi.tolist()
    out["toy_ulo"], out["toy_uhi"] = ulo.tolist(), uhi.tolist()
    incl = {
        "natural": natural_inclusion(toy_f, 2, 1, 1),
        "jacobian": jacobian_inclusion(toy_f, toy_jac, 2, 1, 1),
        "mixed": mixed_jacobian_inclusion(toy_f, toy_jac, 2, 1, 1),
        "mixed_rev": mixed_jacobian_inclusion(toy_f, toy_jac, 2, 1, 1, permutation=[3, 2, 1, 0]),
        "jacobian_const": jacobian_inclusion(
            toy_f, ([[0.9, -0.1, 0.1, 0.0], [-0.2, 0.8, 0.0, 1.0]],
                    [[0.9, 0.1, 0.1, 0.0], [0.2, 0.8, 0.0, 1.0]]), 2, 1, 1),
    }  # fmt: skip
    for name, F in incl.items():
        e = EmbeddingSystem(F, W=W, X=X, U=U)
        a, b = e.successor(lo, hi, ulo, uhi, check_X=False)
        out[f"dt_{name}"] = pair(a, b)
    # continuous time: field and rk4 / euler successors (X large), and a disabled row
    big = Box([-3.0, -3.0], [3.0, 3.0])
    ct = EmbeddingSystem(incl["natural"], time="continuous", tau=0.2, W=W, X=big, U=U,
                         substeps=20)  # fmt: skip
    d_lo, d_hi = ct.field(lo, hi, ulo, uhi)
    out["ct_field"] = pair(d_lo, d_hi)
    out["ct_rk4"] = pair(*ct.successor(lo, hi, ulo, uhi))
    cte = EmbeddingSystem(incl["mixed"], time="continuous", tau=0.2, W=W, X=big, U=U,
                          method="euler", substeps=7)  # fmt: skip
    out["ct_euler_mixed"] = pair(*cte.successor(lo, hi, ulo, uhi))
    small = EmbeddingSystem(incl["natural"], W=W, X=Box([-0.1, -0.1], [0.1, 0.1]))
    a, b = small.successor([[0.0, 0.0]], [[0.1, 0.1]], [[0.5]])
    out["disabled"] = bool(np.all(a > b))
    # trajectory with per-step inputs
    e = EmbeddingSystem(incl["natural"], W=W, X=X, U=U)
    tl, th = e.trajectory([-0.1, 0.0], [0.1, 0.2], [[-0.1], [0.0], [0.2], [0.4]], None, steps=4)
    out["trajectory"] = pair(tl, th)
    # pendulum tubes (source's Sec. 4.2): published and corrected closed-loop inclusions
    for variant in ("published", "corrected"):
        tl, th = repro.pendulum_tube(variant)
        out[f"pendulum_{variant}"] = pair(tl, th)
        out[f"pendulum_{variant}_min"] = repro.constraint_min(tl, th)
    tl, th = repro.euler_map_tube()
    out["euler_map_tube"] = pair(tl, th)
    out["u_ff"] = repro.U_FF.tolist()
    out["K"] = repro.K_GAIN.tolist()
    # counterexample box of the published formula: its image with both variants
    x_nom = np.array([-2.62316773, -2.3836049])
    u_ff = -0.9037063934201592
    clo = np.array([-2.62997915, -2.65326824])
    chi = np.array([-2.58762496, -2.12146624])
    for variant in ("published", "corrected"):
        lf = LinearFeedbackInclusion(
            repro.pendulum_f, repro.pendulum_jac, 2, 1, 1, repro.K_GAIN, variant=variant
        )
        F = lf.at(x_nom, [u_ff], [0.0])
        f_lo, f_hi = F(clo, chi, w_lo=[-0.02], w_hi=[0.02])
        out[f"counter_{variant}"] = pair(f_lo, f_hi)

    # decomposition inclusion = Coogan-Arcak box
    def Fd(x, u, w):
        return np.stack([0.9 * x[:, 0] - 0.1 * x[:, 1] + 0.1 * u[:, 0] + w[:, 0],
                         0.2 * x[:, 0] + 0.8 * x[:, 1] - 0.05 * x[:, 1] ** 3], axis=1)  # fmt: skip

    Wd = Box([-0.01], [0.01])
    D = sign_stable_decomposition(Fd, [[1, -1], [1, 1]], [[1], [0]], W=Wd)
    emb = EmbeddingSystem(decomposition_inclusion(D, 2, 1), W=Wd)
    out["decomp"] = pair(*emb.successor([[0.0, -0.5]], [[0.4, 0.5]], [[0.3]]))

    # jacobian bound inclusion with an input box
    def fj(x, u):
        return np.stack([0.9 * x[:, 0] + 0.1 * np.sin(x[:, 1]), 0.7 * x[:, 1] + 0.1 * u[:, 0]], 1)

    img = JacobianBoundImage(fj, [[0.9, -0.1], [0, 0.7]], [[0.9, 0.1], [0, 0.7]],
                             B_lo=[[0.0], [0.1]], B_hi=[[0.0], [0.1]], w_lo=[-0.01, 0.0],
                             w_hi=[0.01, 0.02])  # fmt: skip
    Fj = jacobian_bound_inclusion(img, n_u=1)
    out["jacbound_point"] = pair(*Fj([[0.0, 0.0]], [[1.0, 2.0]], [[0.5]]))
    out["jacbound_box"] = pair(*Fj([[0.0, 0.0]], [[1.0, 2.0]], [[0.2]], [[0.5]]))
    return out


def grid_cases() -> dict:
    X, U, W = Box([-1.0, -1.0], [1.0, 1.0]), Box([-0.5], [0.5]), Box([-0.05], [0.05])
    emb = EmbeddingSystem(natural_inclusion(toy_f, 2, 1, 1), W=W, X=X, U=U)
    inputs = np.linspace(-0.5, 0.5, 5).reshape(-1, 1)
    ab = build_embedding_abstraction(emb, X, inputs, [10, 10])
    shape = ab.X.shape
    edges = [np.linspace(-1.0, 1.0, 11).tolist()] * 2
    out = {
        "edges": edges,
        "inputs": inputs.tolist(),
        "enabled": to_matlab_order(ab.enabled, shape).astype(int).tolist(),
        "first": to_matlab_order(ab.first, shape).tolist(),
        "last": to_matlab_order(ab.last, shape).tolist(),
        "n_transitions": ab.n_transitions(),
        "safety_domain_size": int(safety(ab, np.ones(ab.n_states, bool)).domain.sum()),
    }

    # continuous time, rotation leaving X midway: a coarse grid with row disabling
    def rot(x, u, w):
        return np.stack([-x[:, 1], x[:, 0]], axis=1)

    Xr = Box([-1.0, -1.0], [1.0, 0.5])
    er = EmbeddingSystem(natural_inclusion(rot, 2), time="continuous", tau=0.3, X=Xr,
                         substeps=6)  # fmt: skip
    re = [np.linspace(-1.0, 1.0, 9).tolist(), np.linspace(-1.0, 0.5, 7).tolist()]
    abr = build_embedding_abstraction(er, Xr, None, RectangularPartition(re))
    sr = abr.X.shape
    out["rot_edges"] = re
    out["rot_enabled"] = to_matlab_order(abr.enabled, sr).astype(int).tolist()
    out["rot_first"] = to_matlab_order(abr.first, sr).tolist()
    out["rot_last"] = to_matlab_order(abr.last, sr).tolist()
    return out


def reference() -> dict:
    repro = _repro()
    return {
        "interval": interval_cases(),
        "embedding": embedding_cases(repro),
        "grid": grid_cases(),
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_embedding.json")
    out.write_text(json.dumps(reference(), separators=(",", ":")) + "\n")
    print(f"wrote {out}")
