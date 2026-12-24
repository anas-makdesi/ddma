"""Pirastehzad, van der Schaft and Besselink, "Hierarchical control of nondeterministic linear
systems using (gamma, delta, rho)-abstraction", IEEE Trans. Autom. Control 71(4), 2590-2597, 2026,
Sec. VI, recomputed with ``ddma.methods.energy_abstraction``.

A ladder of ten circuits (21 states) feeds a device. Ten current sources are to hold the voltage of
the device at 5, although the source voltage w_c is unknown and the device sends back a current d_c.

1. The paper: there is a (1e-4, 1e-4, 1.5)-abstraction with two states. ddma finds one, and one
   with a single state, proven in exact arithmetic for the printed numbers. The paper does not
   print its matrices, so they cannot be compared.
2. Fig. 5: the abstraction is held at 5 and the circuit follows. Without a disturbance d_a of the
   abstraction it does. With one, as in the paper's form, the abstraction found here is pulled
   towards the circuit instead, and the target is missed, with the same gamma, delta, rho.
3. (Not in the paper.) An interface that sets u_c = 0 satisfies the definition with the same
   numbers: the abstraction copies the circuit, and no abstract controller has any effect. (What
   y_c shows then is the charge that the current d_c leaves behind.)

Run: ``python reproductions/tac2026_pirastehzad.py`` (needs CVXPY).
"""

from __future__ import annotations

import numpy as np

from ddma.core import Box, ContinuousTime, EnergyBound, LinearSystem
from ddma.methods.energy_abstraction import (
    EnergyAbstraction,
    EnergyInterface,
    check_energy_abstraction,
    energy_abstraction,
)

GAMMA, DELTA, RHO = 1e-4, 1e-4, 1.5
TARGET = 5.0
#: not printed in the paper: the weights of v_a and d_c, and the fastest rate of the abstraction
CHOSEN = dict(virtual_weight=0.01, disturbance_weight=1.0)
RATE = 5.0


def linear(A, B, C, E):
    def whole(n):
        return Box([-np.inf] * n, [np.inf] * n)

    return LinearSystem(A, B, C=C, E=E, time=ContinuousTime(), state_space=whole(len(A)),
                        input_space=whole(B.shape[1]), output_space=whole(len(C)))  # fmt: skip


def ladder(parts=10, R=10.0, L=0.5, C=0.1, R_out=100.0, C_out=0.1):
    """The network of Figs. 3 and 4: states (V_C1, ..., V_C10, V_C11, I_L1, ..., I_L10), control
    inputs I_u, external signal V_S, disturbance I_D, output V_C11. By Kirchhoff's laws; the paper
    prints the circuit, not the matrices."""
    N = parts
    n = 2 * N + 1
    A, B, E = np.zeros((n, n)), np.zeros((n, N)), np.zeros((n, 2))
    out = R + R_out  # from the last capacitor of the ladder to the output capacitor
    for i in range(N):
        v, j = i, N + 1 + i  # voltage of C_i, current of L_i
        # C_i dV_i/dt = I_i - (current through R_i2), which is I_{i+1} - u_i
        A[v, j] += 1 / C
        B[v, i] += 1 / C
        # L_i dI_i/dt = (voltage at the entry) - R I_i - V_i
        A[j, j] -= R / L
        A[j, v] -= 1 / L
        if i:  # the entry is the exit of the part before: V_{i-1} - R (I_i - u_{i-1})
            A[v - 1, j] -= 1 / C
            A[j, v - 1] += 1 / L
            A[j, j] -= R / L
            B[j, i - 1] += R / L
    E[N + 1, 0] = 1 / L
    # the last exit: the current through R_out is (V_10 + R u_10 - V_11) / out
    current, source = np.zeros(n), np.zeros(N)
    current[N - 1], current[N], source[N - 1] = 1 / out, -1 / out, R / out
    A[N - 1] -= current / C
    B[N - 1] -= source / C
    A[N] += current / C_out
    B[N] += source / C_out
    E[N, 1] = 1 / C_out
    return linear(A, B, np.eye(n)[N : N + 1], E)


def two_states():
    """The voltages of C11 and C10 as the states of an abstraction."""
    return np.eye(21)[:, [10, 9]]


def design(basis=None, driven=False):
    return energy_abstraction(
        ladder(), gap_weight=GAMMA, input_weight=DELTA, feedback_bound=RHO, rate=RATE, basis=basis,
        driven=driven, **CHOSEN,
    )  # fmt: skip


def idle():
    """An abstraction with one state that copies the output of the ladder; the interface leaves the
    ladder alone (R-0164, item 7). Storage a x_c^T Q x_c + b (y_c - x_a)^2."""
    from scipy.linalg import solve_continuous_lyapunov

    c = ladder()
    a, b, push = 1e-5, 1e-3, 1e4
    Q = solve_continuous_lyapunov(c.A.T, -np.eye(21))
    gap = np.hstack([c.C, [[-1.0]]])
    P = b * gap.T @ gap
    P[:21, :21] += a * (Q + Q.T) / 2
    small = linear(np.array([[-RATE]]), np.eye(1), np.eye(1), np.array([[0.0, 1.0]]))
    interface = EnergyInterface(np.vstack([np.zeros((10, 22)), push * gap]), np.zeros((11, 1)), 10)
    bound = EnergyBound(GAMMA, DELTA, feedback_bound=RHO, external=1, storage=P, **CHOSEN)
    return EnergyAbstraction(c, small, bound, interface, 1.0, 0.0)


def figure(r: EnergyAbstraction, target=TARGET):
    """Fig. 5: sines of amplitude 5 and 5.1 (read off the figure) and a bump of the current at
    t = 1. The abstract controller holds x_a at the point with output ``target``
    when d_a = 0."""
    t = np.linspace(0, 5, 5001)
    sine, bump = np.sin(2 * np.pi * t), 0.8 * np.exp(-((t - 1) ** 2) / (2 * 0.2**2))
    A, B, C = r.abstract.A, r.abstract.B, r.abstract.C
    na, ma = len(A), B.shape[1]
    L = np.eye(ma, na)
    M = np.block([[A + B @ L, B], [C, np.zeros((1, ma))]])
    point = np.linalg.lstsq(M, np.r_[np.zeros(na), target], rcond=None)[0]
    s = r.simulate(t, L, np.tile(point[na:], (len(t), 1)), 5 * sine, 5.1 * sine, bump,
                   (np.zeros(21), point[:na]))  # fmt: skip
    gap = np.abs(s["y_a"] - s["y_c"])[:, 0]
    e = s["energies"]
    assert e["gap"] <= e["total"] and gap.max() <= e["peak"]
    late = t > 3
    return {
        "y_a": s["y_a"][late, 0].mean(),
        "y_c": s["y_c"][late, 0].mean(),
        "gap": gap[late].max(),
        "u_c": np.linalg.norm(s["u_c"], axis=1).max(),
        "gap_energy": e["gap"],
        "bound": e["total"],
    }


def cases():
    return {
        "1 state": design(),
        "2 states": design(two_states()),
        "2 states, with d_a": design(two_states(), driven=True),
        "u_c = 0, with d_a": idle(),
    }


def main():
    found = cases()
    print("1, 3. gamma = delta = 1e-4, rho = 1.5, checked exactly")
    for name, r in found.items():
        ok = check_energy_abstraction(r.concrete, r.abstract, r.bound, r.interface)
        print(f"   {name:20s} {'yes' if ok else 'no'}")
    print("2, 3. target 5          mean for t > 3    moved by  largest gap  largest  energy of gap")
    print("                         y_a      y_c      the target t > 3        |u_c|   true   bound")
    print("   paper (Fig. 5)        about 5  about 5              about 0      6e4")
    for name, r in found.items():
        f = figure(r)
        moved = f["y_c"] - figure(r, 0.0)["y_c"]  # what the abstract controller does to y_c
        print(
            f"   {name:20s} {f['y_a'] + 0.0:6.2f}   {f['y_c'] + 0.0:6.2f}   {moved + 0.0:6.2f}"
            f"     {f['gap']:6.2f}       {f['u_c']:5.1f}   {f['gap_energy']:5.2f}"
            f"  {f['bound']:5.1f}"
        )


if __name__ == "__main__":
    main()
