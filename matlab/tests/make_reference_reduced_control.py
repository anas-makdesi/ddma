"""Write reference_reduced_control.json: control through a reduced model
(ddma.methods.reduced_control,
R-0036) on the 7-state building of the ARCH-COMP stochastic benchmark CS2BAS.

Run from the repository root:  python matlab/tests/make_reference_reduced_control.py
run_reduced_control_tests.m computes the same with ddma.steady_state,
ddma.balanced_reduction, ddma.reduced_error_range, ddma.state_range, ddma.output_masks,
ddma.safety_horizon, ddma.control_through_reduction and ddma.full_state_horizon and compares.
The reduced states' signs depend on the SVD, so the end-to-end values are ones that do not
depend on the basis (Markov parameters, error ranges, domain sizes, certified states, closed
loops); the grid of the reduced model is also compared cell by cell with Python's reduced
model given to MATLAB. Cell arrays are written in MATLAB's column-major order.
"""

import json
from pathlib import Path

import numpy as np

from ddma.benchmarks.building_control import system
from ddma.core import Box
from ddma.methods.reduced_control import (
    balanced_reduction,
    build_reduced_abstraction,
    control_through_reduction,
    error_range,
    full_state_horizon,
    output_masks,
    state_range,
    steady_state,
)
from ddma.synthesis.controllers import safety_horizon

STEPS = 6
SAFE = Box([19.5], [20.5])
INPUTS = np.linspace(15.0, 22.0, 8)[:, None]


def to_matlab_order(arr, shape):
    """Reorder the leading (cell) axis from C order to column-major order."""
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(arr)[perm]


def markov(model, k=8):
    s = model.system
    out, P = [], s.C.copy()
    for _ in range(k):
        out.append((P @ s.B).ravel().tolist())
        P = P @ s.A
    return out


def closed_loop(res, plant, x0s, W, rng):
    """Outputs of closed loops from the certified x0s with random disturbances in W."""
    runs = []
    for x0 in x0s:
        mem = res.controller.start(x0)
        if mem is None:
            runs.append(None)
            continue
        x, ys, us = x0.copy(), [float((plant.C @ x0)[0])], []
        ws = rng.uniform(W.lo, W.hi, (STEPS, W.lo.size))
        for k in range(STEPS):
            u, p = res.controller.choose(x, mem)
            us.append(int(p) + 1)
            x = plant.A @ x + plant.B @ u + plant.E @ ws[k] + plant.c
            mem = res.controller.update(mem, p if res.model is not None else u, x)
            ys.append(float((plant.C @ x)[0]))
        runs.append({"w": ws.tolist(), "y": ys, "p": us})
    return runs


def reference() -> dict:
    plant = system(1.0)
    X0, U, W = plant.initial, plant.input_space, plant.disturbance.support
    out = {
        "A": plant.A.tolist(),
        "B": plant.B.tolist(),
        "E": plant.E.tolist(),
        "c": plant.c.tolist(),
        "C": plant.C.tolist(),
        "X0": [X0.lo.tolist(), X0.hi.tolist()],
        "U": [U.lo.tolist(), U.hi.tolist()],
        "W": [W.lo.tolist(), W.hi.tolist()],
        "inputs": INPUTS.tolist(),
        "steps": STEPS,
    }
    uc, wc = 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi)
    out["x_s"] = steady_state(plant, uc, wc).tolist()
    for order in (2, 3):
        m = balanced_reduction(plant, order, uc, wc)
        elo, ehi = error_range(m, X0, U, W, steps=STEPS)
        s = m.system
        rlo, rhi = state_range(s.A, s.B, s.c, X0, U, steps=STEPS, M=m.M, m=m.m)
        out[f"k{order}"] = {
            "hsv": m.truncation.hsv.tolist(),
            "markov": markov(m),
            "Cr_M": (s.C @ m.M).tolist(),
            "Cr_m": (s.C @ m.m).tolist(),
            "Cr_c": (s.C @ s.c).tolist(),
            "y_offset": m.y_offset.tolist(),
            "elo": elo.tolist(),
            "ehi": ehi.tolist(),
            # Python's own reduced model (basis included), for the cell-by-cell comparison
            "Ar": s.A.tolist(),
            "Br": s.B.tolist(),
            "cr": s.c.tolist(),
            "Cr": s.C.tolist(),
            "M": m.M.tolist(),
            "m": m.m.tolist(),
            "rlo": rlo.tolist(),
            "rhi": rhi.tolist(),
        }
    lo, hi = state_range(plant.A, plant.B, plant.c, X0, U, steps=STEPS, E=plant.E, W=W)
    out["full_range"] = {"lo": lo.tolist(), "hi": hi.tolist()}
    # reduced grid with Python's basis: abstraction, masks, horizon domains
    m = balanced_reduction(plant, 2, uc, wc)
    elo, ehi = error_range(m, X0, U, W, steps=STEPS)
    Xr = Box([-3.0, -1.0], [3.0, 1.0])
    ab = build_reduced_abstraction(m, Xr, (12, 10), INPUTS)
    masks = output_masks(ab, m.system.C, m.y_offset, SAFE, elo, ehi)
    hc = safety_horizon(ab, masks)
    sh = ab.X.shape
    out["grid"] = {
        "lo": Xr.lo.tolist(),
        "hi": Xr.hi.tolist(),
        "cells": [12, 10],
        "enabled": to_matlab_order(ab.enabled, sh).astype(int).tolist(),
        "first": to_matlab_order(ab.first, sh).tolist(),
        "last": to_matlab_order(ab.last, sh).tolist(),
        "masks": to_matlab_order(masks.T, sh).T.astype(int).tolist(),
        "domains": to_matlab_order(hc.domains.T, sh).T.astype(int).tolist(),
    }
    # end to end
    rng = np.random.default_rng(5)
    x0s = rng.uniform(X0.lo, X0.hi, (300, 7))
    out["x0s"] = x0s.tolist()
    for order, k in ((2, 40), (3, 16)):
        res = control_through_reduction(
            plant, X0, U, W, SAFE, STEPS, order=order, cells=(k,) * order, inputs=INPUTS
        )
        cert = res.certified(x0s)
        pick = x0s[np.flatnonzero(cert)[:4]]
        out[f"ctr_k{order}"] = {
            "cells": k,
            "grid_lo": res.grid_box.lo.tolist(),
            "grid_hi": res.grid_box.hi.tolist(),
            "domain_sizes": res.controller.controller.domains.sum(axis=1).tolist(),
            "certified": cert.astype(int).tolist(),
            "closed_loop_x0": pick.tolist(),
            "closed_loop": closed_loop(res, plant, pick, W, np.random.default_rng(order)),
            "status": res.guarantee.status,
        }
    res = full_state_horizon(plant, X0, U, W, SAFE, STEPS, cells=(3,) * 7, inputs=INPUTS)
    cert = res.certified(x0s)
    out["full"] = {
        "domain_sizes": res.controller.controller.domains.sum(axis=1).tolist(),
        "certified": cert.astype(int).tolist(),
        "grid_lo": res.grid_box.lo.tolist(),
        "grid_hi": res.grid_box.hi.tolist(),
        "status": res.guarantee.status,
    }
    return out


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_reduced_control.json")
    out.write_text(json.dumps(reference(), separators=(",", ":")) + "\n")
    print(f"wrote {out}")
