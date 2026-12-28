"""Makdesi, Zamani and Jafarpour (CDC 2026), Section VI and Fig. 1: two heated rooms that exchange
heat, controlled through a monotone model of twice the size.

    x+ = [0.85 -0.25; 0.05 0.60] x + diag(0.15, 0.10) u + 0.1 w,   |x|, |u| <= 1,   |w| <= 0.4

The printed margins are computed again. The paper does not print the weights of its network, how
it was trained, or the boxes of its check. Here a network of the same kind (two hidden layers of 60
units) was trained by ddma and stored; the script checks it from scratch, so its area differs
from the printed 2.560.

Run:  python reproductions/cdc2026_makdesi.py            # check the stored network
      python reproductions/cdc2026_makdesi.py --train    # train it again first (minutes)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from common import RESULTS, save

from ddma import benchmarks
from ddma.methods.monotone_barrier import (
    CertifiedBarrier,
    HierarchicalController,
    MonotoneBarrier,
    MonotoneNetwork,
    certify,
    input_cells,
    learn_barrier,
)
from ddma.methods.monotone_hierarchy_recipe import model_of

ENTRY = benchmarks.get("thermal_two_zone")
DATA = Path(__file__).parent / "data" / "cdc2026_makdesi_network.json"
STARTS = ((-0.70, 0.40), (0.70, -0.40), (0.70, 0.70), (-0.70, -0.70))


def two_rooms():
    """The model of Sec. VI with the printed gain."""
    gain = ENTRY.setup["interface_gain_K"]
    return model_of(ENTRY.system, ENTRY.spec.sets["safe"], gain=gain)


def store(certified):
    """Write the network with rounded weights; the rounded one is what gets checked."""
    b, digits = certified.barrier, 6
    data = {
        "weights": [np.round(W, digits).tolist() for W in b.network.weights],
        "biases": [np.round(v, digits).tolist() for v in b.network.biases],
        "shift": b.shift,
    }
    DATA.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def stored(model):
    """The stored network, checked from scratch."""
    d = json.loads(DATA.read_text())
    barrier = MonotoneBarrier(MonotoneNetwork(d["weights"], d["biases"]), d["shift"])
    inputs = input_cells(model)
    return CertifiedBarrier(barrier, model, inputs, certify(barrier, model, inputs, smallest=0.004))


def runs(certified, starts, steps, seed=0):
    """States (starts, steps + 1, 2) and inputs of closed-loop runs. The disturbance is a random
    corner of its box for the first half of the runs and uniform for the others."""
    s, rng = ENTRY.system, np.random.default_rng(seed)
    W, controller = s.disturbance.support, HierarchicalController(certified)
    X, U = [], []
    for i, x in enumerate(np.atleast_2d(starts)):
        controller.start(x)
        states, inputs = [x], []
        for _ in range(steps):
            u = controller.act(x)
            share = rng.integers(2, size=2) if 2 * i < len(starts) else rng.uniform(0, 1, 2)
            x = s.A @ x + s.B @ u + s.E @ (W.lo + share * (W.hi - W.lo))
            states.append(x)
            inputs.append(u)
        X.append(states)
        U.append(inputs)
    return np.array(X), np.array(U)


def figure(certified):
    """The certified initial set, the comfort band, the tightened box and four runs (Fig. 1)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = certified.model
    g = np.linspace(-1.05, 1.05, 500)
    z = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=150)
    inside = certified.barrier(np.hstack([z, -z])).reshape(500, 500)
    ax.contourf(g, g, inside, levels=[-1e9, 0], colors=["#2a78d6"], alpha=0.16)
    ax.contour(g, g, inside, levels=[0], colors=["#2a78d6"], linewidths=2)
    for box, style in ((m.safe, "-"), (m.tight_safe, "--")):
        (a, b), (c, d) = zip(box.lo, box.hi)
        ax.plot([a, b, b, a, a], [c, c, d, d, c], style, color="#666666", lw=1)
    X, _ = runs(certified, STARTS, 40)
    for path in X:
        ax.plot(*path.T, color="#eb6834", lw=1, marker="o", ms=2.5)
        ax.plot(*path[0], "o", color="#eb6834", ms=8, mec="white", mew=1.5)
    note = dict(ha="center", fontsize=8, color="#191919")
    ax.text(0, 1.015, "comfort band", va="bottom", **note)
    ax.text(0, 0.87, "tightened box (dashed)", **note)
    ax.text(0, 0.70, "certified initial set (blue)", **note)
    ax.text(0, -0.76, "four runs of 40 steps (orange)", **note)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal")
    ax.set_xlabel("room 1, distance from 20 °C")
    ax.set_ylabel("room 2, distance from 20 °C")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "cdc2026_makdesi.png")
    plt.close(fig)


def main(train=False, plot=True):
    p, m = ENTRY.reported, two_rooms()
    if train:
        store(learn_barrier(m, seed=2))
    t, C, U = m.tracking, m.tight_safe, m.tight_inputs
    rows = {
        "alpha": t.rate,
        "gamma_bar_w": t.radius,
        "delta": t.state_margin,
        "eta": t.input_margin,
        "C_gamma": np.stack([C.lo, C.hi], axis=1),
        "U_eta": np.stack([U.lo, U.hi], axis=1),
        "area_C_gamma": np.prod(C.hi - C.lo),
    }
    out = {}
    for name, value in rows.items():
        out[name] = np.round(value, 4)
        print(f"{name}: {np.round(value, 3).tolist()}   printed {p[name]}")
    c = stored(m)
    out["area_S0"] = round(c.area(1000), 3)
    print(f"barrier: conditions hold: {c.check.holds}")
    print(f"area_S0: {out['area_S0']} with ddma's network   printed {p['area_S0']}")
    z = C.sample(np.random.default_rng(0), 400)
    X, u = runs(c, z[c.contains(z)][:100], 100)
    out["largest_state"], out["largest_input"] = np.abs(X).max(), np.abs(u).max()
    print(f"100 runs of 100 steps: |x| <= {np.abs(X).max():.2f}, |u| <= {np.abs(u).max():.2f}")
    save("cdc2026_makdesi", {k: np.round(v, 4) for k, v in out.items()})
    if plot:
        figure(c)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="train the network again")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    main(args.train, not args.no_plot)
