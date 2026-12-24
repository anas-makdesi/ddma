"""Reis and Virnik, "Positivity preserving balanced truncation for descriptor systems", SIAM J.
Control Optim. 48(4), 2600-2619, 2009 (read as Matheon preprint 517), Sec. 5, recomputed with
``ddma.methods.positive_reduction``.

1. Example 5.1: ten water reservoirs in continuous time, reduced to five.
2. Example 5.2: squirrels in ten age classes in discrete time, reduced to five.
   For both: the printed reduced matrices, the error bound and the curves of Figs. 5.2, 5.3.
   Two inputs of the paper are misprinted, and its own results show which values it used:
   the pipe between the two groups of reservoirs has conductance d^2 = 0.01 (the text gives the
   diameter d = 0.01), and in both examples the output also contains the inflow.
3. (Not in the paper.) ddma's bound from the gains for constant inputs, and ordinary balanced
   truncation to the same order: more accurate, but no longer a positive system.
4. (Not in the paper.) Two small systems with an algebraic state that copies another state. The
   first has no solution of the inequality (4.1a), against Theorem 4.1. For the second, the
   reduced descriptor system (4.16) in discrete time is wrong. ddma's form handles both.

Run: ``python reproductions/sicon2009_reis.py`` (needs SciPy and cvxpy).
"""

from __future__ import annotations

import itertools

import numpy as np

from ddma.core import Box, ContinuousTime, DiscreteTime, LinearDescriptorSystem
from ddma.methods.positive_reduction import (
    diagonal_gramian,
    is_positive_system,
    positive_balanced_truncation,
    positive_form,
)
from ddma.methods.reduction import balanced_truncation

#: reduced matrices as printed (states 1 to 5; the sixth state is the input)
PRINTED = {
    "reservoirs": (
        [
            [-5.01, 1.32, 1.32, 1.32, 1.32],
            [0.76, -5, 1, 1, 1],
            [0.76, 1, -5, 1, 1],
            [0.76, 1, 1, -5, 1],
            [0.76, 1, 1, 1, -5],
        ],
        [0.45, 0, 0, 0, 0],
        [2.22, 2.90, 2.90, 2.90, 2.90],
    ),
    "squirrels": (
        [
            [0.24, 1.25, 3.74, 5.32, 10.41],
            [0.092, 0, 0, 0, 0],
            [0, 0.16, 0, 0, 0],
            [0, 0, 0.23, 0, 0],
            [0, 0, 0, 0.25, 0],
        ],
        [0.19, 0, 0, 0, 0],
        [2.16, 5.61, 10.61, 15.1, 29.54],
    ),
}


def descriptor(M, A, B, C, time):
    """A descriptor system with inputs in [0, 1]."""
    n = len(A)
    free = Box(np.full(n, -np.inf), np.full(n, np.inf))
    return LinearDescriptorSystem(
        M=M, A=A, B=B, C=C, state_space=free, input_space=Box([0.0], [1.0]), time=time
    )


def with_input_state(A, b, c, time):
    """The paper's form: state (x, u), 0 = -u_state + u, output c x + u_state."""
    n = len(A)
    M, F, B = np.eye(n + 1), np.zeros((n + 1, n + 1)), np.zeros((n + 1, 1))
    M[n, n] = 0.0
    F[:n, :n], F[:n, n], F[n, n], B[n] = A, b, -1.0, 1.0
    return descriptor(M, F, B, np.append(c, 1.0)[None], time)


def reservoirs(coupling=0.01):
    """Example 5.1 with conductance ``coupling`` between reservoirs 1 and 10."""
    K = np.zeros((10, 10))
    K[:5, :5] = K[5:, 5:] = 1.0
    np.fill_diagonal(K, 0.0)
    K[0, 9] = K[9, 0] = coupling
    A = K - np.diag(K.sum(axis=1) + 1.0)
    return with_input_state(A, np.eye(10)[0], np.ones(10), ContinuousTime())


def squirrels():
    """Example 5.2 (the Leslie matrix as printed)."""
    A = np.zeros((10, 10))
    A[0] = [0.24, 0.48, 0.76, 0.76, 0.76, 0.76, 0.76, 0.76, 0.72, 0.64]
    for i, s in enumerate([0.24, 0.30, 0.33, 0.34, 0.33, 0.30, 0.28, 0.24, 0.27]):
        A[i + 1, i] = s
    return with_input_state(A, 0.4 * np.eye(10)[0], np.ones(10), DiscreteTime())


def response(system, points):
    """|G| at the given points (one input, one output)."""
    n = len(system.A)
    A, B, C, D = system.A, system.B, system.C, system.D
    return np.array([(C @ np.linalg.solve(s * np.eye(n) - A, B) + D)[0, 0] for s in points])


def printed_scaling(form):
    """The diagonal t = (p / q)^(1/4) of the balancing transformation, from the solutions of
    smallest trace."""
    s = form.finite
    ct = isinstance(s.time, ContinuousTime)
    p = diagonal_gramian(s.A, s.B, continuous=ct)
    q = diagonal_gramian(s.A.T, s.C.T, continuous=ct)
    return (p / q) ** 0.25


def positive_up_to_signs(system):
    """Whether some choice of signs of the states makes the system positive (balanced truncation
    fixes its states only up to signs)."""
    ct = isinstance(system.time, ContinuousTime)
    for signs in itertools.product((1.0, -1.0), repeat=len(system.A)):
        s = np.array(signs)
        A = system.A * s * s[:, None]
        if ct:
            A = A - np.diag(np.diag(A))
        if min(A.min(), (system.B.T * s).min(), (system.C * s).min()) > -1e-9:
            return True
    return False


def example(name, system):
    sp = positive_balanced_truncation(system, 5, variant="singular_perturbation")
    tr = positive_balanced_truncation(system, 5)
    full, red = sp.form.finite, sp.reduced_finite
    print(f"{name}: kept states {[i + 1 for i in sp.kept]}, positive: {is_positive_system(red)}")
    A, b, c = (np.array(x) for x in PRINTED[name])
    t = printed_scaling(sp.form)[list(sp.kept)]
    print("   largest relative distance to the printed A, B, C")
    for label, u in (("balanced, x = T z (eq. (3.2))", t), ("the other way, z = T x", 1 / t)):
        pairs = ((red.A * u / u[:, None], A), (red.B[:, 0] / u, b), (red.C[0] * u, c))
        worst = [np.max(np.abs(x - y)[y != 0] / np.abs(y[y != 0])) for x, y in pairs]
        print(f"   {label:30s} " + " ".join(f"{w:.2f}" for w in worst))
    w = np.linspace(0, 3, 601) if sp.continuous else np.linspace(0, np.pi, 601)
    z = 1j * w if sp.continuous else np.exp(1j * w)
    g = response(full, z)
    print(f"   |G| at both ends of the figure: {abs(g[0]):.2f}, {abs(g[-1]):.2f}")
    print(f"   2 sum sigma: {sp.lyapunov_bound:.4f}")
    for label, r in (("singular perturbation", sp), ("truncation", tr)):
        err = np.max(np.abs(g - response(r.reduced_finite, z)))
        print(
            f"   {label:22s} largest error {err:.5f}, bound from gains {r.gain_bound:.5f}, "
            f"at every time for 0 <= u <= 1: {r.peak_error_bound().epsilon[0]:.5f}"
        )
    for order in (5, 3):
        try:
            red = balanced_truncation(full, order).reduced
            break
        except ValueError:  # the system has a smaller minimal order
            continue
    err = np.max(np.abs(g - response(red, z)))
    print(
        f"   ordinary balanced truncation, order {order}: largest error below 1e-5: {err < 1e-5}, "
        f"positive for some signs of its states: {positive_up_to_signs(red)}"
    )


def algebraic_copy():
    """x1' = -x1 + u, 0 = 2 x1 - x2, y = x2."""
    M = np.diag([1.0, 0.0])
    A = np.array([[-1.0, 0.0], [2.0, -1.0]])
    return descriptor(M, A, np.array([[1.0], [0.0]]), np.array([[0.0, 1.0]]), ContinuousTime())


def discrete_copy():
    """x1+ = 0.5 x1 + 0.1 x2 + u, x2+ = 0.1 x1 + 0.3 x2, 0 = x2 - x3, y = x1 + x3."""
    M = np.diag([1.0, 1.0, 0.0])
    A = np.array([[0.5, 0.1, 0.0], [0.1, 0.3, 0.0], [0.0, 1.0, -1.0]])
    B = np.array([[1.0], [0.0], [0.0]])
    return descriptor(M, A, B, np.array([[1.0, 0.0, 1.0]]), DiscreteTime())


def source_matrices(form):
    """A_f, B_f, C_f of eq. (4.13), (4.14) from ddma's form."""
    f = form.finite
    return form.V @ f.A @ form.W.T, form.V @ f.B, f.C @ form.W.T


def source_reduction(form, removed):
    """The reduced descriptor system (4.16) of the paper in discrete time, (E, A, B, C), when the
    removed states have [P_r]_22 = I and no state follows the input directly (E_inf = 0,
    B_inf = 0). Read literally (p. 15), the paper then truncates A_f, B_f, C_f and P_r, and
    C_f + C_inf is the kept part of C."""
    Af, Bf, _ = source_matrices(form)
    keep = [i for i in range(len(Af)) if i not in removed]
    P = form.projector[np.ix_(keep, keep)]
    A = Af[np.ix_(keep, keep)] + np.eye(len(keep)) - P
    return P, A, Bf[keep], form.source.C[:, keep]


def copies():
    form = positive_form(algebraic_copy())
    Af, Bf, _ = source_matrices(form)
    print("algebraic copy, continuous time")
    print(f"   A_f = {(Af.round(9) + 0.0).tolist()}, B_f = {Bf.ravel().round(9).tolist()}")
    # A_f X + X A_f^T has the entry 2 x_2 (A_f)_22 = 0 there
    print(f"   entry (2, 2) of (4.1a) for every diagonal X: {Bf[1, 0] ** 2:.0f} > 0")
    print(f"   ddma's finite part: order {form.finite.A.shape[0]}, C = {form.finite.C.item():.0f}")
    form = positive_form(discrete_copy())
    E, A, B, C = source_reduction(form, [1])
    steady = np.linalg.solve(E - A, B)
    one = positive_balanced_truncation(discrete_copy(), 1)
    print("algebraic copy, discrete time, state x2 removed")
    print(f"   true output for u = 1 in the long run:   {form.transfer(1.0).real.item():.3f}")
    print(f"   (4.16): states {steady.ravel().round(3).tolist()}, output {(C @ steady).item():.3f}")
    r = one.reduced_finite
    out = (r.C @ np.linalg.solve(np.eye(1) - r.A, r.B) + r.D).item()
    print(f"   ddma, order 1: output {out:.3f}, proven gap {one.gap.item():.3f}")


def main():
    print("1. and 3.", end=" ")
    example("reservoirs", reservoirs())
    r = positive_balanced_truncation(reservoirs(1e-4), 5)
    small = r.lyapunov_bound < 5e-4  # its digits depend on the processor
    print(f"   with conductance 0.0001 as in the text: 2 sum sigma below 0.0005: {small}")
    print("2. and 3.", end=" ")
    example("squirrels", squirrels())
    print("4.", end=" ")
    copies()


if __name__ == "__main__":
    main()
