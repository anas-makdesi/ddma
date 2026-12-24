"""Niu, Girard, Scarciotti, "Approximate simulation-based hierarchical control of nonlinear
systems" (arXiv:2604.20509v1, 2026), Sec. V: the Cuk converter, recomputed with
``ddma.methods.nonlinear_hierarchical_control``; and Niu, Shakib, Scarciotti, "Bridging
abstraction-based hierarchical control and moment matching" (CDC 2025, read as arXiv:2512.06875v1),
Sec. IV: two masses and two springs.

1. The steady states (31), the matrix (29) and its decay rate.
2. The bounds of Fig. 6 and Remark 10.
3. Figs. 7 and 8. The input v is not printed; six pulses read off Fig. 7 (times) with amplitudes
   that the printed voltage levels determine.
4. Figs. 9 and 10: the abstract system follows the converter exactly. (40) is misprinted, and the
   figures start at the steady state of Figs. 7 and 8, not at the printed start state.
5. ddma's bounds for the same problem.
6. The linear example of the 2025 paper. Its gains K and K_hat are not printed, only their
   eigenvalues, so ddma places the same eigenvalues with its own gains.

Run: ``python reproductions/arxiv2026_niu.py [--plot FILE]``.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.signal import place_poles

from ddma.core import Box
from ddma.methods.nonlinear_hierarchical_control import (
    BilinearSystem,
    design_interface,
    equilibrium_abstraction,
    moment,
)

# Table I
RI, L1, C2, E, GL, L3, C4 = 0.05, 10e-3, 11e-3, 12.0, 44.7e-3, 10e-3, 11e-3
#: (29)
M_PAPER = np.array(
    [
        [0.4804, 0.0102, 0.0002, -0.0093],
        [0.0102, 0.5304, 0.0081, 0.0001],
        [0.0002, 0.0081, 0.4824, -0.0135],
        [-0.0093, 0.0001, -0.0135, 0.5304],
    ]
)
#: M >= 0.52 C^T C (after (37)); dividing by it gives the scaling M >= C^T C of ddma
SCALE = 0.52
XI0 = 0.6156
#: Fig. 7: v = amplitude on [start, end)
PULSES = ((3, 6, 60.0), (9, 11, -60.0), (14, 15, -30.0), (17, 18, -35.0), (21, 22, 2.0),
          (25, 26, 15.0))  # fmt: skip
LEVELS = (-19.11, -80.90, -44.27, -4.31, -12.48, -32.91)


def small(value, level) -> str:
    """A number, or "below ..." when it is only integration error."""
    return f"{value:.2f}" if value > level else f"below {level:g}"


def converter() -> BilinearSystem:
    """The averaged model (25)."""
    A = [[-RI / L1, -1 / L1, 0, 0], [1 / C2, 0, 0, 0], [0, 0, 0, -1 / L3], [0, 0, 1 / C4, -GL / C4]]
    N = [[[0, 1 / L1, 0, 0], [-1 / C2, 0, 1 / C2, 0], [0, -1 / L3, 0, 0], [0, 0, 0, 0]]]
    return BilinearSystem(
        A, N, np.zeros((4, 1)), [E / L1, 0, 0, 0], [[0, 0, 0, 1]], Box([0], [1]), "Cuk converter"
    )


def chi(z) -> float:
    """The denominator of (31)."""
    return (z - 1) ** 2 + GL * RI * z**2


def delta_paper(z) -> float:
    """(39)."""
    return chi(float(np.ravel(z)[0])) ** 2


def pulses(t, z=None) -> float:
    """v of Fig. 7."""
    return sum(a for s, e, a in PULSES if s <= t < e)


def paper_design(delta=delta_paper, correction=False):
    """The design of the source: (29), rate 1 (its lambda = 2 is for the square), (39), (42)."""
    s = converter()
    a = equilibrium_abstraction(s, Box([0], [0.95]))
    return design_interface(s, a, rate=1.0, M=M_PAPER / SCALE, delta=delta, correction=correction)


def item_1():
    """Steady states and certificate."""
    s = converter()
    z = np.linspace(0, 0.95, 20)
    printed = np.array(
        [E / chi(t) * np.array([GL * t**2, 1 - t, GL * t * (t - 1), t * (t - 1)]) for t in z]
    )
    own = np.array([s.steady_state(t) for t in z])
    print("1. Steady states and matrix (29)")
    print(f"   (31) equals the state at rest: {np.allclose(printed, own, rtol=1e-9)}")
    L = np.linalg.cholesky(M_PAPER).T
    rates = []
    for u in (0.0, 1.0):
        F = L @ s.state_matrix(u) @ np.linalg.inv(L)
        rates.append(-np.linalg.eigvalsh(F + F.T)[-1])
    print(f"   largest lambda in (28) for (29): {min(rates):.4f} (printed: 2)")
    c = 1 / np.linalg.inv(M_PAPER)[3, 3]
    print(f"   largest c with M >= c C^T C: {c:.4f} (printed: 0.52)")


def theta(D, z, delta) -> float:
    """||theta(z)|| of (37) with q = 0, in the scaling of the source."""
    return D.gain([z]) * np.sqrt(SCALE) * delta(z)


def item_2():
    """Fig. 6 and Remark 10."""
    D = paper_design()
    z = np.linspace(0, 0.95, 951)
    one = [theta(D, t, lambda _: 1.0) for t in z]
    two = [theta(D, t, delta_paper) for t in z]
    print("2. Fig. 6 and Remark 10 (q = 0)")
    print(f"   delta = 1: largest {max(one):.1f} at xi = {z[np.argmax(one)]:.2f} (printed: 1760)")
    print(
        f"   delta of (39): largest {max(two):.3f} at xi = {z[np.argmax(two)]:.2f} (printed: 12.35 "
        f"at 0.95); at 0.95 it is {two[-1]:.3f}"
    )
    bound = np.sqrt(1 / 0.26) * max(two) * 60
    print(f"   error bound (38) for |v| <= 60: {bound:.1f} V (printed: 1453.22)")
    print(f"   the same without the factor sqrt 2 (R-0172, item 2): {bound / np.sqrt(2):.1f} V")


def travel(z0):
    """The abstract states between the pulses, exactly up to quadrature error."""
    out, z = [z0], z0
    for s, e, a in PULSES:
        z = solve_ivp(lambda t, q, a=a: a * delta_paper(q), (s, e), [z], rtol=1e-11, atol=1e-13).y[
            0, -1
        ]
        out.append(float(z))
    return out


def item_3():
    """Figs. 7 and 8."""
    D = paper_design(correction=True)
    kappa = lambda z: float(converter().steady_state(z)[3])  # noqa: E731
    z = travel(XI0)
    print("3. Figs. 7 and 8")
    print("   levels of psi: " + ", ".join(f"{kappa(t):.2f}" for t in z))
    print("   printed:       " + ", ".join(f"{v:.2f}" for v in LEVELS) + " (one level is missing)")
    x0 = converter().steady_state(XI0)
    breaks = [t for p in PULSES for t in p[:2]]
    runs = {}
    for name, design in (("with q", D), ("without q", paper_design())):
        r = design.simulate(x0, [XI0], pulses, 30.0, breaks=breaks, n_eval=6001, rtol=1e-7)
        e = (r["y_hat"] - r["y"])[:, 0]
        runs[name] = r
        print(
            f"   {name}: psi - y between {e.min():.2f} and {e.max():.2f} V, u between "
            f"{r['u'].min():.3f} and {r['u'].max():.3f}"
        )
    return runs


def wave(t) -> float:
    """The triangle wave of Sec. V-D: 2/pi times the integral of sign(sin), minus 1."""
    s = np.mod(t, 2 * np.pi)
    return 2 / np.pi * (s if s <= np.pi else 2 * np.pi - s) - 1


def b_printed(x, chi_value) -> float:
    """(40) for a given value of the source's chi."""
    y, g = x[3], GL * RI
    den = C4 * E * chi_value * (E + chi_value - g * chi_value + E * g - 4 * g * y)
    return -2 * (x[2] - GL * y) * (y - E + g * y) ** 2 / den


def item_4():
    """Figs. 9 and 10."""
    D, s = paper_design(), converter()
    x0 = np.array([10.3256, 2.0561, -4.9785, -6.9732])
    z0, v0 = D.follow_output(x0, 0.5)
    root = np.sqrt(E**2 - 4 * GL * RI * x0[3] ** 2)
    print("4. Figs. 9 and 10")
    print(f"   m(x0) = {z0[0]:.4f} (printed: 0.3677)")
    print(
        f"   b(x0) = {v0[0]:.3f}; (40) as printed gives {b_printed(x0, root**2):.3f}, with "
        f"the root of chi it gives {b_printed(x0, root):.3f}"
    )

    def u(t):
        return 0.3 * wave(t - 2) + 0.1 * np.sin(2 * np.pi * (t - 2)) + 0.45

    def link(x):
        return b_printed(x, np.sqrt(E**2 - 4 * GL * RI * x[3] ** 2))

    def rhs(t, q):
        return np.r_[s.rhs(q[:4], u(t)), delta_paper(q[4:]) * link(q[:4])]

    t = np.r_[np.linspace(0, 1, 2001), np.linspace(1, 20, 1901)[1:]]
    late = t >= 1
    for name, start, z_start in (
        ("printed x0", x0, z0),
        ("steady state of Figs. 7 and 8", s.steady_state(XI0), [XI0]),
    ):
        q = solve_ivp(rhs, (0, 20), np.r_[start, z_start], t_eval=t, rtol=1e-7, atol=1e-8,
                      max_step=0.05).y  # fmt: skip
        y, yh = q[3], np.array([s.steady_state(z)[3] for z in q[4]])
        v = np.array([D.follow_output(x, u(tk))[1][0] for x, tk in zip(q[:4].T, t)])
        b = np.array([link(x) for x in q[:4].T])
        print(f"   from the {name}:")
        print(f"      corrected (40) equals ddma's link: {np.allclose(b, v, rtol=1e-6, atol=1e-6)}")
        print("      largest |psi - y| on [0, 20]: " + small(abs(y - yh).max(), 1e-3))
        for part, when in ((~late, "first second"), (late, "after that")):
            print(
                f"      {when}: y between {y[part].min():.1f} and {y[part].max():.1f}, v between "
                f"{v[part].min():.0f} and {v[part].max():.0f}"
            )
    return t, y, yh, v


def item_5():
    """ddma's bounds."""
    print("5. ddma")
    P = paper_design()
    U = paper_design(delta="unit_gain")
    z = travel(XI0)
    # the abstract motion of Fig. 7, joined from 600 straight pieces per pulse
    t_k, z_k = [0.0], [XI0]
    for (t0, t1, amp), start in zip(PULSES, z):
        T = np.linspace(t0, t1, 601)
        q = solve_ivp(lambda t, q, amp=amp: amp * delta_paper(q), (t0, t1), [start], t_eval=T,
                      rtol=1e-11, atol=1e-13).y[0]  # fmt: skip
        keep = slice(1, None) if t0 == t_k[-1] else slice(None)
        t_k += list(T[keep])
        z_k += list(q[keep])
    t_k.append(30.0)
    z_k.append(z_k[-1])
    plan = U.plan_error(t_k, z_k, refine=20)
    print(
        "   proven error along the motion of Fig. 7 (3600 straight pieces), with or without q: "
        f"{plan.largest:.1f} V"
    )
    # from the first to the second level with |v| <= nu and a proven error nu sup(G delta) = 5 V
    c, d = z[0], z[1]
    slow = quad(lambda t: 1 / delta_paper(t), c, d)[0]
    top, on_path = (
        max(P.gain([t]) * delta_paper(t) for t in np.linspace(p, q, 951))
        for p, q in ((0, 0.95), (c, d))
    )
    print("   seconds from -19.1 to -80.9 V with a proven error of 5 V and one bound on |v|:")
    print(f"      (39), bound for all abstract states: {slow * top / 5:.0f}")
    print(f"      (39), bound for the states on the way: {slow * on_path / 5:.0f}")
    print(f"      delta = 1 / G: {U.travel_time(c, d, 5.0):.1f}")
    return plan


def item_6():
    """The linear example of the 2025 paper."""
    k1, k2, m1, m2 = 100.0, 50.0, 20.0, 10.0
    A = np.array(
        [[0, 0, 1, 0], [0, 0, 0, 1], [-(k1 + k2) / m1, k2 / m1, 0, 0], [k2 / m2, -k2 / m2, 0, 0]]
    )
    B = np.array([[0, 0], [0, 0], [1 / m1, 0], [0, 1 / m2]])
    C = np.eye(2, 4)
    F = np.array([[0.0, 10], [-10, 0]])
    G = np.hstack([np.zeros((2, 2)), np.eye(2)])
    P = np.array([[1.0, 0], [0, 1], [0, 10], [-10, 0]])
    Q = np.array([[-1850.0, -50], [-50, -950]])
    Mm, D = np.eye(2, 4), np.eye(4)[:, 2:]
    EE = np.array([[0.0, -10, 1, 0], [10, 0, 0, 1]])
    N = np.vstack([-Q @ Mm, EE])
    Gam = np.vstack([np.eye(2), np.zeros((2, 2))])
    print("6. Two masses and two springs (CDC 2025)")
    ok = {
        "(11)": np.allclose(P @ F, A @ P + B @ Q) and np.allclose(C @ P, np.eye(2)),
        "(17)": np.allclose(Mm @ A, F @ Mm + G @ N) and np.allclose(G @ Gam, Mm @ B),
        "Thm. 6": np.allclose(P @ Mm + D @ EE, np.eye(4)) and np.allclose(Mm @ P, np.eye(2)),
    }
    print("   printed matrices satisfy " + ", ".join(f"{k}: {v}" for k, v in ok.items()))
    size = np.sort(np.abs(np.linalg.eigvals(A)))[::-2]
    print(f"   eigenvalues of A: +-{size[0]:.4f}i, +-{size[1]:.4f}i (as printed)")
    print(f"   -Q M has the entry {-Q[0, 0]:.0f} where N is printed with -1850 (no effect on G N)")
    K = -place_poles(A, B, [-3 + 1.5j, -3 - 1.5j, -5 + 2j, -5 - 2j]).gain_matrix
    m_open, Pi = moment(A, B, C, F, Q)
    m_closed, _ = moment(A + B @ K, B, C, F, Q - K @ P)
    print(
        f"   Thm. 4: P is the solution of (3): {np.allclose(Pi, P)}, moments of (1) and (14) "
        f"equal: {np.allclose(m_open, m_closed)}"
    )
    Kh = -place_poles(F, G[:, 2:], [-5 + 5j, -5 - 5j]).gain_matrix
    Kh = np.vstack([np.zeros((2, 2)), Kh])
    x0, z0 = np.array([6.7794, -1.3348, -0.5875, 1.2143]), np.array([-4.2811, 0.8733])
    R = np.ones((2, 4))

    def v9(t):
        return np.zeros(4)

    def v10(t):
        return np.array([51.032 * np.sin(4 * t), -25.945 * np.sign(np.sin(6 * t)), 0,
                         48.056 * np.cos(3 * t)])  # fmt: skip

    def u11(t):
        return np.zeros(2)

    def u12(t):
        return np.array([296.881 * np.sign(np.sin(2 * t)), -161.659 * np.cos(3 * t)])

    def direct(v):
        def rhs(t, q):
            x, z = q[:4], q[4:]
            return np.r_[A @ x + B @ (R @ v(t) + Q @ z + K @ (x - P @ z)), F @ z + G @ v(t)]

        return rhs

    def link(u):
        def rhs(t, q):
            x, z = q[:4], q[4:]
            v = N @ x + Gam @ u(t) + Kh @ (z - Mm @ x)
            return np.r_[A @ x + B @ u(t), F @ z + G @ v]

        return rhs

    T = np.linspace(0, 6, 1201)
    for name, rhs in (("Fig. 9", direct(v9)), ("Fig. 10", direct(v10)), ("Fig. 11", link(u11)),
                      ("Fig. 12", link(u12))):  # fmt: skip
        q = solve_ivp(rhs, (0, 6), np.r_[x0, z0], t_eval=T, rtol=1e-9, atol=1e-10, max_step=0.01).y
        e = np.linalg.norm(q[:2] - q[4:], axis=0)
        late = e[T >= 4].max()
        print(f"   {name}: |y - psi| starts at {e[0]:.2f}, largest after 4 s "
              + small(late, 1e-3))  # fmt: skip


def plot(path, runs, link):
    """The counterparts of Figs. 7, 8 and 10."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = runs["with q"]
    fig, ax = plt.subplots(3, 1, figsize=(7, 8), layout="constrained")
    ax[0].plot(r["t"], r["y"], label="converter y")
    ax[0].plot(r["t"], r["y_hat"], "--", label="small model")
    ax[0].set(ylabel="output voltage (V)", title="Fig. 8")
    ax[0].legend()
    for name, q in runs.items():
        ax[1].plot(q["t"], (q["y_hat"] - q["y"])[:, 0], label=name)
    ax[1].set(xlabel="time (s)", ylabel="error (V)")
    ax[1].legend()
    t, y, yh, _ = link
    ax[2].plot(t, y, label="converter y")
    ax[2].plot(t, yh, "--", label="small model")
    ax[2].set(xlabel="time (s)", ylabel="output voltage (V)", title="Fig. 10")
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    item_1()
    item_2()
    runs_ = item_3()
    link_ = item_4()
    item_5()
    item_6()
    if "--plot" in sys.argv:
        plot(sys.argv[sys.argv.index("--plot") + 1], runs_, link_)
