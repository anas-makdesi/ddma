"""Jagtap, Swikir and Zamani (HSCC 2020, read as arXiv:2002.00257v1), Section 6: one barrier
function per part of a network, for 10,000 heated rooms and 10,000 oscillators.

The paper prints for each example one function B, a controller and gains, and concludes with a
small-gain condition (Thm. 5.5) that the network never enters the unsafe regions. Here

1. the printed numbers are put into the paper's own condition (5.12)/(5.4). They do not satisfy it,
   and no other gains can repair it (R-0331, item 4): the condition makes B tend to 0 along every
   run, but the smallest value of B is 39.88 for the rooms, and 1.99998 and 12.9996 for the
   oscillators;
2. the conclusion is proven in another way, with the same functions (for the
   oscillators with an own controller and a level 0.01 lower): each part keeps its
   own set {B <= level} (ddma.methods.network_certificates);
3. the controller printed for the oscillators, "an arbitrarily chosen w*", is tried with one choice
   of w*: the whole network enters an unsafe region in one step.

Not repeated: the search for the functions (SOSTOOLS, SeDuMi, Z3).

Run:  python reproductions/hscc2020_jagtap.py
"""

import numpy as np
from common import save

from ddma.core import (
    AffineFeedback,
    Box,
    LinearCoupling,
    LinearSystem,
    PolynomialFunction,
    PolynomialSystem,
    Quadratic,
    barrier_decrease,
    check_certificate,
    interconnect,
)
from ddma.methods.network_certificates import PartFunction, certify_network

NONE = Box(np.zeros(0), np.zeros(0))
ROOM = {
    "a": 5e-2, "b": 8e-3, "m": 3.6e-3, "T_e": 15.0, "T_h": 55.0,
    "B": (0.07456, -3.18, 73.79), "u": (-0.002398, 0.5357), "level": 40.0,
    "kappa": 0.65, "gamma": 0.5, "alpha": 1.5,
    "start": (20.5, 22.5), "cold": (0.0, 20.0), "hot": (23.0, 45.0),
}  # fmt: skip
#: tau, Omega, K; per example B, level, start region, safe interval, gamma (times |w|^2)
PHASE = {"tau": 0.2, "omega": 1.0, "K": 1.0, "kappa": 1.6e-6, "u_max": 0.6}
PHASES = {
    "first": {"B": (10.9427, -34.3775, 29.0), "level": 5.0, "gamma": 0.4368,
              "start": (5 * np.pi / 12, 7 * np.pi / 12), "safe": (np.pi / 3, 2 * np.pi / 3)},
    "second": {"B": (7.2951, -68.7549, 175.0), "level": 15.0, "gamma": 0.2912,
               "start": (17 * np.pi / 12, 19 * np.pi / 12),
               "safe": (4 * np.pi / 3, 5 * np.pi / 3)},
}  # fmt: skip


def room_step(T, near):
    """One step of rooms at ``T`` with the printed controller; ``near``: the sum of both
    neighbours."""
    r = ROOM
    u = r["u"][0] * T + r["u"][1]
    return ((1 - 2 * r["a"] - r["b"] - r["m"] * u) * T + r["a"] * near + r["b"] * r["T_e"]
            + r["m"] * r["T_h"] * u)  # fmt: skip


def room_margin(T, w):
    """Right side minus left side of the printed inequality, B(T+) <= 0.65 B(T) + 0.5 |w|, when
    both neighbours are at ``w``. Negative: it fails."""
    r = ROOM
    return (r["kappa"] * np.polyval(r["B"], T) + r["gamma"] * np.abs(w)
            - np.polyval(r["B"], room_step(T, 2 * w)))  # fmt: skip


def room_part():
    """One room with the printed controller inside; it receives the temperatures of both
    neighbours. The state set is the band between the two unsafe regions."""
    return PolynomialSystem.of(
        lambda x, u, w: [room_step(x[0], w[0] + w[1])],
        Box([ROOM["cold"][1]], [ROOM["hot"][0]]),
        disturbance=Box([ROOM["cold"][1]] * 2, [ROOM["hot"][0]] * 2),
    )


def room_ring(n: int):
    """``n`` rooms in a ring."""
    F = np.zeros((2 * n, n))
    F[2 * np.arange(n), np.arange(n) - 1] = 1
    F[2 * np.arange(n) + 1, (np.arange(n) + 1) % n] = 1
    return interconnect(
        [room_part()] * n, disturbance_coupling=LinearCoupling(F, np.zeros((2 * n, 0))),
        disturbance=NONE, reads="state",
    )  # fmt: skip


def prove_rooms(n: int):
    """Every room of the ring keeps {B <= 40}. All rooms receive the same promises, so one proof
    counts for each of them and for every n >= 3."""
    c2, c1, c0 = ROOM["B"]
    B = PolynomialFunction.of(lambda x: c2 * x**2 + c1 * x + c0, 1)
    start = Box([ROOM["start"][0]], [ROOM["start"][1]])
    f = PartFunction(B, ROOM["level"])
    return certify_network(room_ring(n), [f] * n, start=[start] * n)


def lowest(B) -> float:
    """The smallest value of a printed quadratic function."""
    return B[2] - B[1] ** 2 / (4 * B[0])


def phase_step(theta, pull, u):
    """One step of oscillators; ``pull``: the mean of sin(theta_j - theta_i) over all j."""
    p = PHASE
    return theta + p["tau"] * p["omega"] + p["tau"] * p["K"] * pull + u


def pull(theta):
    """The mean of sin(theta_j - theta_i) over j, for every i."""
    s, c = np.sin(theta), np.cos(theta)
    return s.mean() * c - c.mean() * s


def prove_phase(case: str):
    """One oscillator keeps {B <= level} alone, whatever the others do: the mean of the sines lies
    in [-1, 1]. The controller u = -0.2 - 0.55 e, with e the distance to the lowest point of B, is
    rounded to the nearest of the inputs -0.6, -0.5, ..., 0.6; the rounding error is a disturbance.
    The level is 0.01 lower than printed, because {B <= level} with the printed digits reaches
    up to 0.00007 rad into an unsafe region."""
    p, q = PHASE, PHASES[case]
    e = LinearSystem(
        [[1.0]], [[1.0]], Box([-0.6], [0.6]), Box([-p["u_max"]], [p["u_max"]]),
        E=[[p["tau"] * p["K"], 1.0]], disturbance=Box([-1.0, -0.05], [1.0, 0.05]),
        c=[p["tau"] * p["omega"]],
    )  # fmt: skip
    level = q["level"] - 0.01 - lowest(q["B"])
    law = AffineFeedback([[-0.55]], [-p["tau"] * p["omega"]])
    c = check_certificate(e, Quadratic([[q["B"][0]]]), barrier_decrease(level), law)
    centre = -q["B"][1] / (2 * q["B"][0])
    safe = Box([q["safe"][0] - centre], [q["safe"][1] - centre])
    start = Box([q["start"][0] - centre], [q["start"][1] - centre])
    return c, c.safety(safe, level=level, start=start), centre


def printed_choice(case: str, theta: float, n: int, w: float):
    """The input that the paper's rule picks at ``theta`` when w* has all entries equal to ``w``:
    the smallest u with B(next) <= kappa B(theta) + gamma |w*|^2."""
    p, q = PHASE, PHASES[case]
    inputs = np.round(np.arange(-6, 7) / 10, 1)
    after = phase_step(theta, (n - 1) / n * np.sin(w - theta), inputs)
    bound = p["kappa"] * np.polyval(q["B"], theta) + q["gamma"] * w**2
    return float(inputs[np.polyval(q["B"], after) <= bound].min())


def main():
    rng, n, out = np.random.default_rng(0), 10_000, {}
    r = ROOM
    print("1. Rooms: the printed inequality B(T+) <= 0.65 B(T) + 0.5 |w|")
    print(f"  smallest value of B: {lowest(r['B']):.4f}")
    print(f"  at T = w = 21: right side minus left side {room_margin(21.0, 21.0):.3f}")
    T, w = np.meshgrid(*[np.linspace(r["cold"][1], r["hot"][0], 301)] * 2)
    worst = float(room_margin(T, w).max())
    print(f"  largest margin for T and w in [20, 23]: {worst:.3f} (it holds nowhere there)")
    net = prove_rooms(100)
    G = net.promises[0]
    print(f"  each room alone keeps {{B <= 40}}, inside [{G.lo[0]:.4f}, {G.hi[0]:.4f}]: proven")
    T = rng.uniform(*r["start"], n)
    low, high = T.min(), T.max()
    for _ in range(50):
        T = room_step(T, np.roll(T, 1) + np.roll(T, -1))
        low, high = min(low, T.min()), max(high, T.max())
    print(f"  {n} rooms, 50 steps: between {low:.3f} and {high:.3f}")
    out["rooms"] = {"lowest B": round(lowest(r["B"]), 4), "margin": round(worst, 3),
                    "set": [round(float(G.lo[0]), 4), round(float(G.hi[0]), 4)],
                    "runs": [round(float(low), 2), round(float(high), 2)]}  # fmt: skip
    print("2. Oscillators")
    for case, q in PHASES.items():
        c, _, centre = prove_phase(case)
        half = float(np.sqrt(c.decrease.level / q["B"][0]))
        print(f"  {case}: smallest value of B {lowest(q['B']):.4f}; "
              f"[{centre - half:.4f}, {centre + half:.4f}] is kept: proven")  # fmt: skip
        theta = rng.uniform(*q["start"], n)
        low, high = theta.min(), theta.max()
        for _ in range(20):
            u = np.round(-0.2 - 0.55 * (theta - centre), 1)
            theta = phase_step(theta, pull(theta), u)
            low, high = min(low, theta.min()), max(high, theta.max())
        print(f"    {n} oscillators, 20 steps: between {low:.3f} and {high:.3f}")
        out[case] = {"lowest B": round(lowest(q["B"]), 4),
                     "set": [round(centre - half, 4), round(centre + half, 4)]}  # fmt: skip
    a, limit = PHASES["first"]["start"][0], PHASES["first"]["safe"][0]
    u = printed_choice("first", a, n, 2 * np.pi)
    after = phase_step(a, 0.0, u)
    print(f"  printed rule with w* = 2 pi: all at {a:.4f} take u = {u} and go to {after:.4f}, "
          f"below {limit:.4f} (unsafe)")  # fmt: skip
    out["rule"] = {"from": round(a, 4), "input": u, "to": round(after, 4)}
    save("hscc2020_jagtap", out)


if __name__ == "__main__":
    main()
