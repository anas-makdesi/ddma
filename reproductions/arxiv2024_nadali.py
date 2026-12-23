"""Neural simulation relations (Nadali, Zhong, Trivedi and Zamani, arXiv:2412.01783).

- What the printed numbers say: the validity conditions (14)-(16) for both case studies, whether
  condition (13) can hold with them at all, and how many samples the printed grids need.
- Source inputs that drive the source out of its state set (both case studies), so that no
  relation exists for all inputs.
- Double pendulum (Sec. 5.2, Fig. 4): networks V and K trained by ddma, the step condition proven
  on the whole state and input boxes, and runs of source and target under a controller of the
  source; for the printed error 0.05 and for 0.01.
- Vehicle (Sec. 5.1): how close the target can stay when the source may turn left or right, found
  by optimisation with known equations. Numerical evidence, not a proof.

Not reproduced: a relation for the vehicle and Fig. 2, the authors' networks (not published with
the preprint), the source controllers, all times.

Run:  python reproductions/arxiv2024_nadali.py            (about 1 min)
      python reproductions/arxiv2024_nadali.py --plot     (also figures/arxiv2024_nadali.png)
      python reproductions/arxiv2024_nadali.py --train    (networks again, about 3 min)
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

from ddma.core import Box, DiscreteTimeSystem  # noqa: E402
from ddma.methods.neural_network import NeuralNetwork  # noqa: E402
from ddma.methods.neural_simulation import (  # noqa: E402
    InterfaceNetwork,
    NeuralRelation,
    SystemPair,
    TransferLipschitz,
    as_abstraction,
    certify_relation,
    certify_starts,
    cover_size,
    fit_relation,
    learn_relation,
    transfer,
    validity_conditions,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "arxiv2024_nadali.npz"

#: Secs. 5.1, 5.2 and App. 9.2, 9.3: Lipschitz constants (x, u, h, xh, uh, hh, V, K), eta, gamma,
#: grid widths, epsilon, samples, state boxes of target and source, source inputs
PRINTED = {
    "vehicle": {
        "L": (1.1, 0.1, 1, 1.1, 0.1, 1, 23, 8.32e-5),
        "eta": 0.3, "gamma": 0.016, "e": 0.002, "eh": 0.0005, "epsilon": 0.02, "samples": 5e7,
        "x": ([-2, 0, -1, -1, -1], [3, 8, 1, 1, 1]), "xh": ([-2, 0, -1], [3, 8, 1]), "uh": 0.5,
    },
    "pendulum": {
        "L": (1.098, 0.39, 1, 1.098, 0.091, 1, 13.3, 5.17e-2),
        "eta": 0.1, "gamma": 0.02, "e": 0.015, "eh": 0.0005, "epsilon": 0.05, "samples": 1.5e6,
        "x": ([-0.5] * 4, [0.5] * 4), "xh": ([-0.5] * 2, [0.5] * 2), "uh": 1.0,
    },
}  # fmt: skip


# ----------------------------------------------------------------------------------- systems


def double_pendulum(x, u, w=None, tau=0.01, g=9.8):
    """App. 9.3, target: angles and speeds of two joints, both driven."""
    a, b, c, d = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    return np.stack(
        [
            a + tau * b,
            b + tau * (g * np.sin(a) - np.sin(a - c) * b**2) + tau * 30 * u[:, 0],
            c + tau * d,
            d + tau * (g * np.sin(c) + np.sin(a - c) * d**2) + tau * 39 * u[:, 1],
        ],
        axis=1,
    )


def pendulum(x, u, w=None, tau=0.01, g=9.8):
    """App. 9.3, source: one inverted pendulum."""
    a, b = x[:, 0], x[:, 1]
    return np.stack([a + tau * b, b + tau * g * np.sin(a) + tau * 9.1 * u[:, 0]], axis=1)


def car_5d(x, u, tau=0.1):
    """App. 9.2, target: positions, steering angle, speed, heading."""
    a, b, d, v, s = x.T
    return np.stack(
        [
            a + tau * v * np.sin(s), b + tau * v * np.cos(s), d + tau * u[:, 0],
            v + tau * u[:, 1], s + tau * v * np.tan(d),
        ],
        axis=1,
    )  # fmt: skip


def car_3d(x, u, tau=0.1):
    """App. 9.2, source: positions and heading, speed 1."""
    return x + tau * np.stack([np.sin(x[:, 2]), np.cos(x[:, 2]), u[:, 0]], axis=1)


def pendulum_pair(epsilon):
    """The pair of Sec. 5.2. The source's set is smaller than the target's by epsilon (ddma's
    choice), so that a target within epsilon of the source is inside its own set."""
    r = 0.5 - epsilon
    out = Box([-1, -1], [1, 1])
    return SystemPair(
        DiscreteTimeSystem(
            double_pendulum, Box([-0.5] * 4, [0.5] * 4), Box([-1, -1], [1, 1]),
            output_space=out, output_map=lambda x: x[:, :2],
        ),
        DiscreteTimeSystem(pendulum, Box([-r, -r], [r, r]), Box([-1], [1]), output_space=out),
    )  # fmt: skip


# --------------------------------------------------------------------------- the printed numbers


def printed_values():
    print("Validity conditions with the printed values")
    print(f"{'':10}{'(14) <= gamma':>18}{'(15) <= 2 eta':>18}{'(16) <= eta':>18}")
    for name, q in PRINTED.items():
        c = validity_conditions(TransferLipschitz(*q["L"]), q["e"], q["eh"])
        print(
            f"{name:10}{c['output']:9.4f} <={q['gamma']:6.3f} {c['step']:9.4f} <="
            f"{2 * q['eta']:5.2f} {c['level']:10.4f} <={q['eta']:5.2f}"
        )
    print(
        "With a start pair of (10) whose outputs are within epsilon, condition (13) (V grows by eta"
    )
    print("at every step) and (16) force L_V e / 2 = eta:")
    for name, q in PRINTED.items():
        c = validity_conditions(TransferLipschitz(*q["L"]), q["e"], q["eh"])
        print(
            f"  {name}: {c['level']:.4f} < {q['eta']}: "
            + ("no such networks" if c["level"] < q["eta"] else "possible")
        )
    print("Corrected theorem (R-0114): a margin of eta after the step, not growth; (15) <= eta:")
    for name, q in PRINTED.items():
        c = validity_conditions(TransferLipschitz(*q["L"]), q["e"], q["eh"])
        ok = c["step"] <= q["eta"] and c["output"] <= q["gamma"] and c["level"] <= q["eta"]
        print(f"  {name}: {c['step']:.4f} against {q['eta']}: {'enough' if ok else 'not enough'}")
    print("Samples: points of a grid of all pairs, of those with outputs within epsilon, and of")
    print("the source's inputs")
    for name, q in PRINTED.items():
        (lo, hi), (lo_h, hi_h), e = q["x"], q["xh"], q["e"]
        every = cover_size(np.r_[lo, lo_h], np.r_[hi, hi_h], e)
        near = cover_size(np.r_[lo_h, lo[2:]], np.r_[hi_h, hi[2:]], e) * cover_size(
            [-q["epsilon"]] * 2, [q["epsilon"]] * 2, e
        )
        inputs = cover_size([-q["uh"]], [q["uh"]], q["eh"])
        print(
            f"  {name}: {every:.2g}, {near:.2g}, {inputs}; printed |T_d| = {q['samples']:.2g} pairs"
        )


def slow_interface():
    """What the printed L_K allows when the source may choose between its extreme inputs from one
    pair (R-0114, item 6): half of the distance between the two source outputs, less the
    distance the target's outputs can have."""
    print("\nSmallest error with the printed L_K, all source inputs allowed")
    L_K = PRINTED["pendulum"]["L"][7]
    print(f"  pendulum, 1 step: {(0.01 * 9.1 * 2 - 0.01 * 30 * L_K * 2) / 2:.4f} (printed 0.05)")
    L_K = PRINTED["vehicle"]["L"][7]
    x, d = np.zeros((2, 3)), np.zeros(5)  # sources; bounds on the distance of the targets
    for _ in range(4):
        u = L_K * max(1.0, d.max(), np.abs(x[0] - x[1]).max())
        d = d + 0.1 * np.array(
            [d[3] + d[4], d[3] + d[4], u, u, np.tan(1) * d[3] + d[2] / np.cos(1) ** 2]
        )
        x = car_3d(x, np.array([[0.5], [-0.5]]))
    error = (np.abs(x[0] - x[1])[:2].max() - d[:2].max()) / 2
    print(f"  vehicle, 4 steps from heading 0: {error:.4f} (printed 0.02)")


def leaving():
    """Inputs that drive the source out of its set, whatever the target does."""
    print("\nSteps until the source leaves its state set, largest over a grid of starts")
    n = np.linspace(-1, 1, 41)
    x = np.stack(np.meshgrid(n, n, indexing="ij"), -1).reshape(-1, 2) * 0.5
    steps, inside = 0, np.ones(len(x), bool)
    while inside.any():
        x = pendulum(x, np.ones((len(x), 1)))
        inside &= np.abs(x).max(axis=1) <= 0.5
        steps += 1
    print(f"  pendulum with input 1: {steps}")
    x = np.stack([np.zeros(41), np.zeros(41), n], axis=1)  # the best case: from the lower edge
    steps, inside = 0, np.ones(len(x), bool)
    while inside.any():
        x = car_3d(x, np.zeros((len(x), 1)))
        inside &= x[:, 1] <= 8
        steps += 1
    print(f"  vehicle with input 0: {steps}")
    print("  vehicle with any input: x2 grows by at least 0.1 cos(1) = 0.0540 per step, so at most")
    print(f"  {int(8 / (0.1 * np.cos(1))) + 1} steps")


# ------------------------------------------------------------------------------- the pendulum


def train():
    out = {}
    for epsilon, options in ((0.05, {}), (0.01, {"fast": 0.05, "attempts": 2})):
        relation, certificate = learn_relation(
            pendulum_pair(epsilon),
            epsilon,
            rng=np.random.default_rng(0),
            certify=lambda r: certify_relation(r, max_boxes=60, max_counterexamples=3),
            **options,
        )
        print(epsilon, certificate, relation.share(np.random.default_rng(1)), flush=True)
        for key, network in (("V", relation.V), ("K", relation.K.network)):
            for i, (W, b) in enumerate(zip(network.weights, network.biases)):
                out[f"{epsilon}/{key}/W{i}"], out[f"{epsilon}/{key}/b{i}"] = W, b
        np.savez_compressed(DATA, **out)


def load(epsilon) -> NeuralRelation:
    with np.load(DATA, allow_pickle=False) as data:
        parts = {}
        for key in "VK":
            W = []
            b = []
            while f"{epsilon}/{key}/W{len(W)}" in data:
                b.append(data[f"{epsilon}/{key}/b{len(W)}"])
                W.append(data[f"{epsilon}/{key}/W{len(W)}"])
            parts[key] = NeuralNetwork(W, b)
    p = pendulum_pair(epsilon)
    return NeuralRelation(p, parts["V"], InterfaceNetwork(parts["K"], p.U.lo, p.U.hi), epsilon)


def runs(relation, count=100, steps=500):
    """Runs under a source controller that keeps the pendulum upright and adds a random signal,
    from random source states; the target starts at related states."""
    rng, p = np.random.default_rng(3), relation.pair
    out = []
    while len(out) < count:
        x0_hat = rng.uniform(-0.25, 0.25, 2)
        x0 = (
            np.r_[x0_hat, rng.uniform(-0.25, 0.25, 2)]
            + np.r_[rng.uniform(-1, 1, 2) * relation.epsilon, 0, 0]
        )
        if not relation.contains(x0, x0_hat):
            continue
        signal = np.repeat(rng.uniform(-0.1, 0.1, steps // 25 + 1), 25)

        def controller(k, z, signal=signal):
            return np.clip(-(9.8 * z[0] + 4 * z[0] + 4 * z[1]) / 9.1 + signal[k], -1, 1)

        run = transfer(relation, x0, x0_hat, controller, steps)
        assert run["source_inside"].all() and np.all(np.abs(run["x"]) <= p.X.hi)
        out.append(run)
    return out


def double_pendulum_results(plot):
    print("\nDouble pendulum: V with 12 neurons, K with 16, trained by ddma")
    kept = None
    for epsilon in (0.05, 0.01):
        relation = load(epsilon)
        certificate = certify_relation(relation)
        p = relation.pair
        print(f"  epsilon = {epsilon}: {'proven' if certificate.holds else 'NOT proven'}, "
              f"{certificate.n_boxes} boxes; related share of the pairs within epsilon "
              f"{relation.share(np.random.default_rng(1)):.3f}")  # fmt: skip
        if not certificate.holds:
            continue
        start = fit_relation(p, epsilon, rng=np.random.default_rng(0), rounds=0)
        proof = "proven" if certify_relation(start).holds else "not proven"
        print(f"    before training: {proof}, share {start.share(np.random.default_rng(1)):.3f}")
        # one related start for every state of the source: equal outputs, second joint at rest
        starts_at = np.vstack([np.eye(2), np.zeros((2, 2))]), np.zeros(4)
        starts = certify_starts(relation, *starts_at, p.Xh, p.X)
        print(f"    every source state has a related target state (x_hat, 0, 0): {starts}")
        done = runs(relation)
        errors = np.array([r["error"] for r in done])
        print(f"    {len(done)} runs of {errors.shape[1] - 1} steps: largest output error "
              f"{errors.max():.4f}, at the end {errors[:, -1].max():.4f}")  # fmt: skip
        if kept is None:
            kept = done
            result = as_abstraction(relation, certificate, starts=starts_at)
            print("    " + result.describe().replace("\n", "\n    "))
    if plot:
        figure(kept)


def figure(done):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    t = 0.01 * np.arange(len(done[0]["error"]))
    for r in done[:10]:
        a.plot(t, r["error"], lw=0.8, color="tab:blue")
        b.plot(t, r["x_hat"][:, 0], lw=0.8, color="tab:orange")
        b.plot(t, r["x"][:, 0], lw=0.8, ls="--", color="tab:blue")
    a.axhline(0.05, color="k", lw=0.8)
    a.set(xlabel="time (s)", ylabel="output error")
    b.set(xlabel="time (s)", ylabel="first angle: source (line), target (dashed)")
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "arxiv2024_nadali.png", dpi=150)


# -------------------------------------------------------------------------------- the vehicle


def turning_error(straight, turn, seed, rounds=25):
    """The smallest largest output error found for a target that must serve two futures: the
    source drives straight for ``straight`` steps and then turns with input +0.5 or -0.5
    for ``turn`` steps. The target's start and inputs are free but the same until the turn.
    Repeated linear programs on the linearised runs with a trust region: a local optimum."""
    rng = np.random.default_rng(seed)
    n = 5 + 2 * straight + 4 * turn
    z, source = np.zeros((2, 3)), [np.zeros((2, 2))]
    for k in range(straight + turn):
        z = car_3d(z, np.array([[0.5], [-0.5]]) * (k >= straight))
        source.append(z[:, :2])
    source = np.array(source).transpose(1, 0, 2)

    def run(q):
        x = np.repeat(q[:, None, :5], 2, axis=1).reshape(-1, 5)
        before = q[:, 5 : 5 + 2 * straight].reshape(len(q), straight, 2)
        after = q[:, 5 + 2 * straight :].reshape(len(q), 2, turn, 2)
        out = [x]
        for k in range(straight + turn):
            u = np.repeat(before[:, k], 2, axis=0) if k < straight else (
                after[:, :, k - straight].reshape(-1, 2)
            )  # fmt: skip
            x = car_5d(x, u)
            out.append(x)
        y = np.stack(out, axis=1).reshape(len(q), 2, -1, 5)
        return (y[..., :2] - source).reshape(len(q), -1), y[..., 2:].reshape(len(q), -1)

    def cost(q):
        e, s = run(q[None])
        return np.abs(e).max() + 10 * max(np.abs(s).max() - 1, 0.0)

    q = np.zeros(n)
    q[3] = 1.0
    if seed:
        q[4], q[5:] = 0.02 * rng.normal(), 0.2 * rng.normal(size=n - 5)
    best, reach, step = cost(q), 0.3, 1e-6 * np.eye(n)
    for _ in range(rounds):
        e, s = run(np.vstack([q + step, q - step]))
        E, S = ((a[:n] - a[n:]).T / 2e-6 for a in (e, s))
        e, s = (a[0] for a in run(q[None]))
        one, none = np.ones((len(e), 1)), np.zeros((len(s), 1))
        answer = linprog(
            np.r_[np.zeros(n), 1.0],
            A_ub=np.block([[E, -one], [-E, -one], [S, none], [-S, none]]),
            b_ub=np.r_[-e, e, 1 - s, 1 + s],
            bounds=[(max(-1 - v, -reach), min(1 - v, reach)) for v in q] + [(0, None)],
            method="highs",
        )
        if answer.x is None:
            reach *= 2
            continue
        new = q + answer.x[:n]
        if cost(new) < best - 1e-7:
            q, best = new, cost(new)
            reach *= 1.3
        else:
            reach *= 0.4
        if reach < 1e-5:
            break
    return best


def vehicle():
    print("\nVehicle: smallest output error found when the source turns left or right after a")
    print("straight piece (known equations, best of 6 local searches; printed epsilon 0.02)")
    for straight, turn in ((5, 10), (10, 15)):
        best = min(turning_error(straight, turn, seed) for seed in range(6))
        print(f"  {straight} steps straight, {turn} steps turning: {best:.2f}")
    # the printed Lipschitz constant 1.1: derivatives of the heading and of x1 at the corner
    row = 1 + 0.1 * np.tan(1) + 0.1 / np.cos(1) ** 2
    print(f"  Lipschitz constant of the target in x, infinity norm: {row:.3f} (printed 1.1)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true", help="train the stored networks again")
    ap.add_argument("--plot", action="store_true", help="write the figure")
    a = ap.parse_args()
    if a.train:
        return train()
    printed_values()
    slow_interface()
    leaving()
    double_pendulum_results(a.plot)
    vehicle()


if __name__ == "__main__":
    main()
