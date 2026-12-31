"""Wooding, Zhang, Johnson and Lavaei (NeuS 2026, read as arXiv:2605.20108v1), Section 6 and
Appendix C: neural networks as safety functions over several steps, for three systems with two
states known from one run.

For each system the paper trains a network B with a few neurons and lets Z3 or dReal prove
(9a) B <= 0 on the first states, (9b) B > (k - 1) eps on the unsafe states, (9c) B grows by at most
eps in one step, (9d) B is after k steps from {B <= 0} not above its first value. Here

1. the system is computed from one run of the printed length, and compared with the printed one;
2. the two networks that the paper prints are put into its own conditions. (9a) to (9c) hold,
   (9d) fails for both, and no numbers that round to the printed ones satisfy it. The weaker
   conditions that the conclusion needs fail for the printed numbers too, with the paper's k. The
   first function does prove the conclusion, but with k = 14;
3. networks of the printed shapes that do satisfy all four are trained and proven, also with
   k = 1, which are ordinary barrier functions;
4. simulated runs from the first states all leave the state set, about which the paper assumes that
   they stay. After that no certificate says anything. None of them was unsafe.

Not repeated: Z3 and dReal, run times, the network of the pendulum (not printed).

Run:  python reproductions/neus2026_wooding.py
"""

import numpy as np
from common import save

from ddma.core import Box, CertificateNotProven, DiscreteTimeSystem
from ddma.methods.neural_certificates import (
    CertificateNetwork,
    check_k_inductive,
    find_barrier,
    system_from_run,
)
from ddma.numerics.inequalities import prove_nonpositive

NONE = Box(np.zeros(0), np.zeros(0))
X = Box([-2, -2], [2, 2])
EPS = 0.1


def oscillation(x, u=None, w=None):
    """The first system, Sec. 6.1."""
    a, b = x[:, 0], x[:, 1]
    s = np.sin(a) ** 2
    return np.stack([a + 0.1 * (b + np.exp(-a) + s), b + 0.1 * (a - s + np.cos(a) ** 2)], axis=1)


def polynomial(x, u=None, w=None):
    """The second system, App. C.1."""
    a, b = x[:, 0], x[:, 1]
    return np.stack([a + 0.1 * (b + 2 * a * b), b + 0.1 * (-a + 2 * a**2 - 2 * b**2)], axis=1)


def pendulum(x, u=None, w=None):
    """The third system, App. C.2, with its printed controller."""
    a, b = x[:, 0], x[:, 1]
    push = (-0.981 * a + b) / 0.1
    return np.stack([a + 0.1 * b, b + 0.1 * (9.81 * np.sin(a) - b + push)], axis=1)


#: the printed B of the first system as a network with two sine and two cosine neurons
B_FIRST = CertificateNetwork(
    [[[0.54, -1.32], [0.58, -0.47], [0.72, -0.06], [0.80, -0.05]], [[-0.55, -1.35, 0.65, 0.12]]],
    [[1.14, 0.29, 1.40, 1.31], [0.99]],
    [("sin", "sin", "cos", "cos")],
)


def monomials(x):
    """x1^2, x1 x2, x1, x2^2, x2, 1: the terms of the second printed B."""
    a, b = x[:, 0], x[:, 1]
    return [a * a, a * b, a, b * b, b, 1.0]


C_SECOND = np.array([0.02, 0.02, -0.12, -0.04, 0.04, 0.10])


def b_second(x):
    """The printed B of the second system."""
    return sum(c * m for c, m in zip(C_SECOND, monomials(x)))


SYSTEMS = {
    "oscillation": {
        "f": oscillation, "k": 2, "first": ([0.5, -2], [1.5, -1]),
        "avoid": ([-0.5, 0.6], [0.5, 1.8]),
        "terms": lambda x: np.stack(
            [x[:, 0], x[:, 1], np.exp(-x[:, 0]), np.exp(-x[:, 1]), np.sin(x[:, 0]) ** 2,
             np.cos(x[:, 0]) ** 2], axis=1),
        "from": [0.5, -1], "length": 7, "hidden": (4,), "kinds": [("sin", "sin", "cos", "cos")],
    },
    "polynomial": {
        "f": polynomial, "k": 3, "first": ([0.5, -2], [1.5, -1]), "avoid": ([-2, -0.5], [-1, 0.5]),
        "terms": lambda x: np.stack(
            [x[:, 0], x[:, 1], x[:, 0] * x[:, 1], x[:, 0] ** 2, x[:, 1] ** 2], axis=1),
        "from": [0.5, -2], "length": 6, "hidden": (2,), "kinds": "square",
    },
    "pendulum": {
        "f": pendulum, "k": 2, "first": ([-0.5, -1.5], [0.5, -1]), "avoid": ([0, 0.1], [1, 1.1]),
        "terms": lambda x: np.stack([x[:, 0], x[:, 1], np.sin(x[:, 0]), np.cos(x[:, 0])], axis=1),
        "from": [0.5, -1.5], "length": 5, "hidden": (32,), "kinds": "square",
    },
}  # fmt: skip


def boxes(name):
    """The first and the unsafe states."""
    return Box(*SYSTEMS[name]["first"]), Box(*SYSTEMS[name]["avoid"])


def true_system(name):
    """The printed equations."""
    return DiscreteTimeSystem(SYSTEMS[name]["f"], X, NONE)


def model(name):
    """The system from one run of the printed length."""
    p = SYSTEMS[name]
    run = [np.array(p["from"], float)]
    for _ in range(p["length"]):
        run.append(p["f"](run[-1][None])[0])
    return system_from_run(run, p["terms"], X)


def after(f, x, k):
    """k steps of f."""
    for _ in range(k):
        x = f(x)
    return x


def printed_conditions(name, V):
    """The proven room in (9a) to (9c); the state of a fine grid where (9d) fails most, and by
    how much."""
    p = SYSTEMS[name]
    f, k = p["f"], p["k"]
    r = (k - 1) * EPS
    first, avoid = boxes(name)
    proofs = [
        prove_nonpositive(V, first.lo, first.hi),
        prove_nonpositive(lambda x: r - V(x), avoid.lo, avoid.hi),
        prove_nonpositive(lambda x: V(f(x)) - V(x) - EPS, X.lo, X.hi, when=lambda x: V(x) - r),
    ]
    axis = np.linspace(-2, 2, 401)
    x = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    now = V(x)
    growth = np.where(now <= 0, V(after(f, x, k)) - now, -np.inf)
    i = int(np.argmax(growth))
    assert all(q.proven for q in proofs) and growth[i] > 0
    return [float(q.slacks[0]) for q in proofs], x[i], float(growth[i])


def refuted_where_runs_stay(name, V):
    """A state with B <= 0 from which k steps stay in the state set and end at B > 0, with both
    values: the conclusion needs that there is none (R-0337)."""
    f, k = SYSTEMS[name]["f"], SYSTEMS[name]["k"]
    axis = np.linspace(-2, 2, 401)
    x = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    y, ok = x, V(x) <= 0
    for _ in range(k):
        y = f(y)
        ok &= np.all(np.abs(y) <= 2, axis=1)
    i = int(np.argmax(np.where(ok, V(y), -np.inf)))
    assert ok[i] and V(y)[i] > 0
    return x[i], float(V(x)[i]), float(V(y)[i])


def first_for_every_rounding(x):
    """The first printed B at x, for all 17 numbers within 0.005 of the printed ones: proven lower
    bounds of -B(x) and of the growth of B in two steps."""
    x = np.asarray(x, float)
    y = after(oscillation, x[None], 2)[0]
    c = np.concatenate([np.ravel(B_FIRST.weights[0]), B_FIRST.biases[0], B_FIRST.weights[1][0],
                        B_FIRST.biases[1]])  # fmt: skip

    def value(c, z):
        out = c[:, 16]
        for j in range(4):
            inner = c[:, 2 * j] * z[0] + c[:, 2 * j + 1] * z[1] + c[:, 8 + j]
            out = out + c[:, 12 + j] * (np.sin(inner) if j < 2 else np.cos(inner))
        return out

    low, high = c - 0.005, c + 0.005
    below = prove_nonpositive(lambda c: value(c, x), low, high)
    grows = prove_nonpositive(lambda c: value(c, x) - value(c, y), low, high)
    assert below.proven and grows.proven
    return float(below.slacks[0]), float(grows.slacks[0])


def second_for_every_rounding(x):
    """The same for the second printed B and three steps; B is linear in its numbers, so the
    corners decide."""
    x = np.asarray(x, float)[None]
    at = np.array([float(np.squeeze(m)) for m in monomials(x)])
    then = np.array([float(np.squeeze(m)) for m in monomials(after(polynomial, x, 3))])
    d = then - at
    return (
        float(-(C_SECOND @ at) - 0.005 * np.abs(at).sum()),
        float(C_SECOND @ d - 0.005 * np.abs(d).sum()),
    )


def search(name, system, **how):
    """The first network that is proven, over at most twelve starts of the training."""
    p = SYSTEMS[name]
    for seed in range(12):
        try:
            return find_barrier(
                system, *boxes(name), rng=np.random.default_rng(seed), epsilon=EPS, leaves=True,
                rounds=12, **{"hidden": p["hidden"], "activations": p["kinds"], **how},
            )  # fmt: skip
        except CertificateNotProven:
            continue
    raise AssertionError(f"{name}: no network was proven")


def runs(name, count=10_000, steps=200):
    """Share of the runs from random first states that leave the state set, the latest step at which
    one does, and the number that is unsafe at some step."""
    f = SYSTEMS[name]["f"]
    first, avoid = boxes(name)
    x = first.sample(np.random.default_rng(0), count)
    inside, unsafe, last = np.ones(count, bool), np.zeros(count, bool), 0
    for t in range(1, steps + 1):
        with np.errstate(all="ignore"):
            x = f(x)
        out = ~np.all(np.abs(x) <= 2, axis=1)
        if np.any(out & inside):
            last = t
        inside &= ~out
        unsafe |= np.all((x >= avoid.lo) & (x <= avoid.hi), axis=1)
    return 1 - inside.mean(), last, int(unsafe.sum())


def main():
    out = {}
    print("1. The system from one run")
    models = {}
    for name in SYSTEMS:
        s = models[name] = model(name)
        x = X.sample(np.random.default_rng(1), 10_000)
        miss = float(np.max(np.abs(s.dynamics(x, None, None) - SYSTEMS[name]["f"](x))))
        assert miss < 1e-6
        print(f"  {name}: {SYSTEMS[name]['length']} steps give the printed system (off by < 1e-6)")
    print("2. The printed networks in the printed conditions")
    for name, V in (("oscillation", B_FIRST), ("polynomial", b_second)):
        rooms, x, growth = printed_conditions(name, V)
        k = SYSTEMS[name]["k"]
        room = ", ".join(f"{a:.4f}" for a in rooms)
        print(f"  {name}: (9a), (9b), (9c) proven with room {room}")
        print(f"    (9d) fails: from ({x[0]:.2f}, {x[1]:.2f}), where B <= 0, B grows by "
              f"{growth:.4f} in {k} steps")  # fmt: skip
        weaker = refuted_where_runs_stay(name, V)
        print(f"    also the weaker conditions, only while runs stay in the state set: from "
              f"({weaker[0][0]:.3f}, {weaker[0][1]:.3f}) with B = {weaker[1]:.4f} to B = "
              f"{weaker[2]:.4f} after {k} steps inside")  # fmt: skip
        out[name] = {"room": [round(a, 4) for a in rooms], "worst": round(growth, 4)}
    for name, x, rounding in (("oscillation", [0.3, -2.0], first_for_every_rounding),
                              ("polynomial", [2.0, -1.1], second_for_every_rounding)):  # fmt: skip
        below, grows = rounding(x)
        assert below > 0 and grows > 0
        print(f"  {name}: at ({x[0]}, {x[1]}), for all numbers that round to the printed ones, "
              f"B <= {-below:.3f} and it grows by at least {grows:.3f}")  # fmt: skip
        out[name]["every rounding"] = [round(-below, 3), round(grows, 3)]
    late = check_k_inductive(true_system("oscillation"), B_FIRST, 14, 0.15 / 13,
                             *boxes("oscillation"), leaves=True)  # fmt: skip
    print(f"  oscillation: with k = {late.k} and eps = 0.15 / 13 the weaker conditions are proven")
    out["oscillation"]["k that works"] = late.k
    print("3. Own networks, trained and proven")
    for name, s in models.items():
        k = SYSTEMS[name]["k"]
        found = search(name, s, k=k, conditions="printed")
        again = check_k_inductive(true_system(name), found.V, k, EPS, *boxes(name),
                                  conditions="printed", leaves=True)  # fmt: skip
        print(f"  {name}: all four conditions, k = {k}, {found.V.n_parameters} parameters: proven")
        plain = search(name, s, k=1, conditions="printed")
        check_k_inductive(true_system(name), plain.V, 1, EPS, *boxes(name),
                          conditions="printed", leaves=True)  # fmt: skip
        print("    the same with k = 1, an ordinary barrier function: proven")
        out.setdefault(name, {})["proven"] = [again.k, 1]
    print("4. 10000 simulated runs from the first states, 200 steps")
    for name in SYSTEMS:
        share, last, unsafe = runs(name)
        print(f"  {name}: {100 * share:.0f} % leave the state set, the last at step {last}; "
              f"{unsafe} unsafe")  # fmt: skip
        out[name]["runs"] = {"leave": float(share), "last": last, "unsafe": unsafe}
    save("neus2026_wooding", out)


if __name__ == "__main__":
    main()
