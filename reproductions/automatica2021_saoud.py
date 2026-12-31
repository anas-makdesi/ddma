"""Saoud, Girard and Fribourg, "Assume-guarantee contracts for continuous-time systems",
Automatica 134:109910, 2021 (read as the preprint HAL hal-02196511v2), Examples 5 to 11, checked
with ``ddma.methods.continuous_contracts``.

The paper has no numerical results; its examples say when contracts compose and when not.

1. Example 5: a loop whose runs end in finite time.
2. Example 6: weak contracts in a loop fail.
3. Examples 7 and 8: the same loop with a sampled or delayed output is safe.
4. Example 9: open guarantees break Theorem 2.
5. Example 10: a margin makes the contract strong.
6. Example 11: two linear parts in a loop, by Theorem 3.
7. A DC microgrid with 100 units from a later paper (Cherkaoui Dekkaki et al. 2026,
   arXiv:2609.36539v1, Sec. V), whose Theorem 4.1 sharpens Theorem 3.
8. (Not in the paper.) Why ddma asks for the sets K_i: a loop that meets every premise of
   Theorem 3 as printed and leaves its guarantee (theory register R-0159, item 6).

Run: ``python reproductions/automatica2021_saoud.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.core import Box, ContinuousTime, ContinuousTimeSystem, LinearCoupling, LinearSystem
from ddma.core.network.interconnection import interconnect
from ddma.core.system.exponential import matrix_exponential
from ddma.methods.continuous_contracts import (
    InvarianceContract,
    check_network_contracts,
    composition_rule,
    falsify_network_contracts,
)

HALF_LINE = Box([0.0], [np.inf])


def root_loop(minus_x: bool):
    """x' = sqrt(w) (Example 6) or x' = sqrt(w) - x (Example 10), read as w = x; the external
    input of both examples is 0 and is left out."""

    def f(x, u, w):
        return np.sqrt(np.maximum(w, 0.0)) - (x if minus_x else 0.0)

    part = ContinuousTimeSystem(f, HALF_LINE, Box([], []), HALF_LINE, initial=Box([0.0], [0.0]))
    return interconnect([part], disturbance_coupling=LinearCoupling(F_y=[[1.0]]))


def root_bounds(minus_x: bool):
    def bounds(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi):
        less = (x_hi, x_lo) if minus_x else (0.0, 0.0)
        return np.sqrt(np.maximum(w_lo, 0)) - less[0], np.sqrt(np.maximum(w_hi, 0)) - less[1]

    return bounds


def verdict(report):
    return f"Theorem {report.rule.theorem}" if report else "no guarantee: " + report.failures[0]


def example_5():
    t = np.array([0.0, 0.5, 0.9, 0.99])
    x = 1 / (1 - t)
    print("1. Example 5: x' = x^2, x(0) = 1 has x = 1/(1 - t):", " ".join(f"{v:.0f}" for v in x))


def example_6():
    net = root_loop(False)
    zero = Box([0.0], [0.0])
    c = InvarianceContract(zero, disturbances=zero, lipschitz="state", bounds=root_bounds(False))
    r = check_network_contracts(net, [c])
    print(f"2. Example 6: the part alone keeps x = 0: {r.faces[0].proven}; loop: {verdict(r)}")
    t = np.linspace(0, 4, 9)
    gap = np.abs(t / 2 - np.sqrt(t**2 / 4)).max()
    print(f"   x = t^2/4 solves the loop ({gap < 1e-12}), up to {t[-1] ** 2 / 4:.0f}")


def examples_7_and_8():
    rule = composition_rule([(0, 0)], strong=[0])
    h, steps = 0.01, 1000
    for name, read in (
        ("7 (sampled every 0.5)", lambda x, k: x[(k // 50) * 50]),
        ("8 (delayed by 0.5)", lambda x, k: x[k - 50] if k > 50 else 0.0),
    ):
        x = np.zeros(steps + 1)
        for k in range(steps):  # the read value does not depend on the current step
            x[k + 1] = x[k] + h * np.sqrt(read(x, k))
        print(f"3. Example {name}: Theorem {rule.theorem}; largest |x| up to t = 10: {x.max():.0f}")


def example_9():
    rule = composition_rule([(0, 0)], strong=[0], closed=False)
    print(
        f"4. Example 9: theorem {rule.theorem}, {rule.why}; x = w = y = t is a run, |x| < 1 fails"
    )


def example_10():
    net, a = root_loop(True), 2.0
    for eps in (0.0, 0.5, 2.0, 2.5):
        c = InvarianceContract(
            Box([0.0], [a]),
            disturbances=Box([0.0], [a**2]),
            margin=eps,
            signal_set=HALF_LINE,
            lipschitz="state",
            bounds=root_bounds(True),
        )
        r = check_network_contracts(net, [c])
        print(f"5. Example 10, a = 2, margin {eps}: {verdict(r)}")
    t = np.linspace(0, 20, 201)
    s = np.exp(-t / 2)
    x = (1 - s) ** 2
    gap = np.abs((1 - s) * s - (np.sqrt(x) - x)).max()
    print(f"   x = (1 - exp(-t/2))^2 solves the loop ({gap < 1e-12}), up to {x.max():.4f}")


def example_11():
    a, b = (1.0, 2.0), (1.0, 3.0)
    top = max(b)
    parts = [
        LinearSystem(
            A=[[-ai]], E=[[ai]], state_space=Box([-10.0], [10.0]), input_space=Box([], []),
            disturbance=Box([-10.0], [10.0]), initial=Box([0.0], [bi]), time=ContinuousTime(),
        )
        for ai, bi in zip(a, b)
    ]  # fmt: skip
    net = interconnect(parts, disturbance_coupling=LinearCoupling(F_y=[[0, 1], [1, 0]]))
    cs = [InvarianceContract(Box([0.0], [top]))] * 2
    r = check_network_contracts(net, cs)
    print(f"6. Example 11, a = {a}, b = {b}: {verdict(r)}, K = [0, {top:.0f}]^2, "
          f"smallest inward speeds {[f.slack for f in r.faces]}")  # fmt: skip
    print(
        "   simulated runs that leave K:", falsify_network_contracts(net, cs, horizon=5, step=0.1)
    )
    r = check_network_contracts(net, [InvarianceContract(Box([0.0], [bi])) for bi in b])
    print(f"   with [0, b_i] in place of [0, b]: {verdict(r)}")


def microgrid(n: int):
    """x_i' = (-(x_i - 48)/0.1 + 5 - I_i - sum_j (x_i - x_j)/0.5) / 0.0022 on a ring, three
    neighbours to each side; w_i = (I_i, x_j)."""
    C, Rd, R, nominal, current = 2.2e-3, 0.1, 0.5, 48.0, 5.0
    hood = [[(i + d) % n for d in (-3, -2, -1, 1, 2, 3)] for i in range(n)]
    part = LinearSystem(
        A=[[(-1 / Rd - 6 / R) / C]],
        E=[[-1 / C] + [1 / R / C] * 6],
        c=[(nominal / Rd + current) / C],
        state_space=Box([0.0], [100.0]),
        input_space=Box([], []),
        disturbance=Box([-50.0] + [0.0] * 6, [50.0] + [100.0] * 6),
        time=ContinuousTime(),
    )
    F_y, F_v = np.zeros((7 * n, n)), np.zeros((7 * n, n))
    for i in range(n):
        F_v[7 * i, i] = 1
        F_y[7 * i + 1 + np.arange(6), hood[i]] = 1
    net = interconnect(
        [part] * n,
        disturbance_coupling=LinearCoupling(F_y=F_y, F_v=F_v),
        disturbance=Box(np.zeros(n), np.full(n, 12.0)),
    )
    return net, C


def example_microgrid(n: int = 100):
    net, C = microgrid(n)
    K = Box([47.2], [48.6])
    cs = [InvarianceContract(K)] * n
    r = check_network_contracts(net, cs, initial="invariant")
    slack = {round(f.slack * C, 6) for f in r.faces}
    print(f"7. Microgrid, {n} units, loads in [0, 12] A: {verdict(r)}, {2 * n} faces, "
          f"smallest inward current {slack} A")  # fmt: skip
    for lo, hi in ((-0.99, 12.99), (-1.01, 12.0), (0.0, 13.01)):
        d = Box(np.full(n, lo), np.full(n, hi))
        ok = check_network_contracts(net, cs, disturbances=d, initial="invariant").proven
        print(f"   loads in [{lo}, {hi}] A: {ok}")
    # Sec. V-C: steps between 1.5 and 10.5 A every 5 s, an offset per unit, 5 % noise
    A = np.array(net.system.rhs(np.eye(n), None, np.zeros((n, n)))).T
    c0 = net.system.rhs(np.zeros(n), None, np.zeros(n))
    A -= c0[:, None]
    dt = 0.01
    S = matrix_exponential(np.block([[A, np.eye(n)], [np.zeros((n, 2 * n))]]) * dt)
    P, Q = S[:n, :n], S[:n, n:]
    rng = np.random.default_rng(0)
    offset = rng.uniform(-1.5, 1.5, n)
    x = 47.2 + np.arange(n) / (n - 1) * 1.4
    lo, hi, ends = x.min(), x.max(), []
    for k in range(int(20 / dt)):
        level = 1.5 if int(k * dt / 5 + 1e-9) % 2 == 0 else 10.5
        load = np.clip((level + offset) * (1 + rng.uniform(-0.05, 0.05, n)), 0, 12)
        x = P @ x + Q @ (c0 - load / C)
        lo, hi = min(lo, x.min()), max(hi, x.max())
        if (k + 1) % 500 == 0:
            ends.append(x.mean())
    print(f"   simulated up to t = 20: voltages in [{lo:.2f}, {hi:.2f}] V, mean at the end of each "
          f"step {' '.join(f'{v:.2f}' for v in ends)} V")  # fmt: skip
    print(f"   equal loads 1.5 A: {48 + 0.1 * (5 - 1.5):.2f} V (printed 48.35), "
          f"10.5 A: {48 + 0.1 * (5 - 10.5):.2f} V (printed 47.35)")  # fmt: skip


def without_sets():
    """a_i' = 1, b_i' = a_i - 2 w_i, w_i = a_j, state set b_i <= 0, start 0, S = {-1 <= a <= 0}."""
    t = np.linspace(0, 1, 5)
    alone = t**2 / 2  # smallest b_i(t) while w_i <= 0
    loop = -(t**2) / 2
    print("8. State set b <= 0. A part alone, w <= 0: b >= " + " ".join(f"{v:.2f}" for v in alone)
          + ": it has no run past t = 0, so its contract holds")  # fmt: skip
    print("   the loop: b = " + " ".join(f"{v:.2f}" for v in loop + 0.0) + ", a = "
          + " ".join(f"{v:.2f}" for v in t) + ": a <= 0 fails")  # fmt: skip


if __name__ == "__main__":
    example_5()
    example_6()
    examples_7_and_8()
    example_9()
    example_10()
    example_11()
    example_microgrid()
    without_sets()
