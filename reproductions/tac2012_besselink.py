"""Reproduce the examples of Besselink, van de Wouw and Nijmeijer on the reduction of large linear
systems with a small nonlinear part, as printed in Besselink's thesis (TU Eindhoven, 2012,
doi:10.6100/IR732541), Ch. 3 (the full version of IEEE TAC 2012, doi:10.1109/TAC.2011.2170449) and
Ch. 4 (doi:10.1109/CDC.2009.5400886 and later work).

1. the error bound of Thm. 3.6 from the printed gains (Fig. 3.6);
2. the supported beam (Sec. 3.7), whose data are not printed: gains, bounds and Figs. 3.7 to 3.9
   from beam data that ddma inferred from the printed frequency response;
3. Table 4.1 from the printed gains, which does **not** follow from the thesis' own formulas;
4. the damped beam (Sec. 4.6), inferred in the same way, and Fig. 4.8;
5. two statements of the thesis that are false as printed (eq. (3.34) and Thm. 4.9).

The analysis is in docs/theory/R-0171.md. Run: python reproductions/tac2012_besselink.py
"""

import math

import numpy as np

from ddma.benchmarks.flexible_beam import damped_beam, supported_beam
from ddma.core.system.exponential import linear_flow
from ddma.methods.lure_reduction import (
    energy_error_from_gains,
    peak_error_from_gains,
    reduce_lure,
)

# thesis eqs. (3.93) and (3.95), kappa = 6, order 4
GAINS_3 = np.array([[3.741e-4, 1.623e-3], [4.096e-2, 1.454e-1]])
ERRORS_3 = np.array([[4.322e-6, 1.057e-5], [5.596e-3, 9.161e-3]])
# thesis eqs. (4.74), (4.75) and (4.76), order 4
GAINS_4 = np.array([[4.195e-4, 8.590e-4], [8.319e-2, 1.718e-1]])
A_PRIORI_4 = 6.522e-2
ERRORS_4 = np.array([[1.748e-4, 3.800e-5], [5.447e-3, 1.027e-2]])
TABLE_41 = {3: (0.1214, 2.157e-4), 4: (0.3060, 2.694e-4), 5: (None, 6.449e-4)}


def simulate(system, u, h, T):
    """The closed loop from rest under ``u(t)`` (one input), with the matrix exponential for the
    linear part (its fast modes are stiff) and a second-order splitting for the nonlinear part.
    Returns y and z on the grid."""
    n, block = system.n_x, system.block
    N = round(T / h)
    E, _, J = linear_flow(system.linear.A, h, c=np.eye(n))
    B, C = J @ system.linear.B, system.linear.C
    force = u((np.arange(N) + 0.5) * h)
    x, z = np.zeros(n), np.zeros((1, block.n_z))
    y, zs = np.empty(N + 1), np.empty(N + 1)
    for k in range(N):
        out = C @ x
        y[k], zs[k], w = out[0], z[0, 0], out[1:][None]
        middle = z + h / 2 * block.flow(z, w)
        x = E @ x + B @ np.r_[force[k], block.output(middle, w)[0]]
        w = (w + (C[1:] @ x)[None]) / 2
        z = z + h * block.flow(z + h / 2 * block.flow(z, w), w)
    y[N], zs[N] = (C @ x)[0], z[0, 0]
    return y, zs


def without_mu(gains, errors, mu):
    """Thesis eq. (4.26) with the factor mu left out of its last term: gives Table 4.1."""
    b = energy_error_from_gains(gains, errors, mu)
    return errors[0, 0] + errors[0, 1] * b.v + (gains + errors)[0, 1] * b.dw


def show(M):
    return "  ".join(f"{x:.3e}" for x in np.ravel(M))


def main():
    beam = supported_beam()
    print("1. Thm. 3.6 with the printed gains (Fig. 3.6)")
    for size in (2e2, 4e2, 6e2, 8e2, 1e3, 1e6):
        b = peak_error_from_gains(GAINS_3, ERRORS_3, beam.block, size)
        print(f"   |u| <= {size:9.0f}: |y - yr| <= {b.epsilon[0]:.4g}")

    print("2. Supported beam (inferred data), order 4; gains yu, yv, wu, wv")
    red, red6 = reduce_lure(beam, 4), reduce_lure(beam, 6)
    g = red._gains("peak")
    print(f"   gains   {show(g['full'])}\n   printed {show(GAINS_3)}")
    print(f"   errors  {show(g['error'])}\n   printed {show(ERRORS_3)}")
    runs = (
        ("3.7", red, 1e3, lambda t: 1e3 * np.sin(2 * np.pi * 10 * t), 1e-4, 3.0, 0.5),
        ("3.8", red, 1e6, _square(1e6, 144), 1 / 144 / 300, 1.5, 0.05),
        ("3.9", red6, 1e6, _square(1e6, 144), 1 / 144 / 300, 1.5, 0.05),
    )
    printed = {"3.7": "0.058, 2.7e-04", "3.8": "3.13, 3.1", "3.9": "3.13, 0.33"}
    for name, r, size, u, h, T, last in runs:
        full, small = (simulate(s, u, h, T)[0] for s in (r.full, r.reduced))
        keep = slice(-round(last / h), None)
        bound = r.peak_error_bound(size).epsilon[0]
        gap = np.abs(full - small)
        assert gap.max() <= bound
        print(
            f"   Fig. {name} (order {r.order}): |y| {np.abs(full[keep]).max():.2g}, error "
            f"{gap[keep].max():.2g} at the end (figure: {printed[name]}); bound {bound:.3g}"
        )

    print("3. Table 4.1 (a priori, a posteriori)")
    for kappa, row in TABLE_41.items():
        for name, errors, value in zip(
            ("a priori    ", "a posteriori"), (np.full((2, 2), A_PRIORI_4), ERRORS_4), row
        ):
            if value is None:
                continue
            right = energy_error_from_gains(GAINS_4, errors, kappa).epsilon
            wrong = without_mu(GAINS_4, errors, kappa)
            print(
                f"   kappa = {kappa}, {name}: printed {value:.3e}, formula {right:.3e}, "
                f"formula without mu {wrong:.3e}"
            )

    print("4. Damped beam (inferred data), order 4")
    damped = damped_beam()
    red = reduce_lure(damped, 4)
    g = red._gains("energy")
    print(f"   gains   {show(g['full'])}\n   printed {show(GAINS_4)}")
    print(f"   errors  {show(g['error'])}\n   printed {show(ERRORS_4)}")
    top = red.energy_error_bound(errors="a_priori")
    print(f"   2 x discarded singular values {top.a_priori_error:.3e}, printed {A_PRIORI_4:.3e}")
    print(f"   |y - yr|_2 / |u|_2 <= {red.energy_error_bound().epsilon:.3e}")
    for size in (10, 100):
        y, z = simulate(damped, _square(size, 15), 1 / 15 / 1000, 0.5)
        print(
            f"   Fig. 4.8 with |u| = {size}: |y| {np.abs(y).max():.2g}, |z| {np.abs(z).max():.2g}"
        )
    limit = energy_error_from_gains(np.zeros((2, 2)), GAINS_4, 4).epsilon
    print(
        f"   figure: 0.046 and 0.38; with |u| = 10 the printed gains allow at most "
        f"{10 * limit:.2g} for the root mean square of y"
    )

    print("5. False as printed")
    print("   eq. (3.34): 1 / (s + 1) cut to order 0: L1 norm 1, bound 0.5 (with factor 2: 1)")
    # G = 1 + 1 / (s + 1): Re G >= |G|^2 / 2; positive real singular value 3 - 2 sqrt 2
    pi, eps = 3 - 2 * math.sqrt(2), 0.5
    print(
        f"   Thm. 4.9: 1 + 1 / (s + 1) cut to 1: error 1, claimed {(1 + 1 / eps) * pi:.3f}, "
        f"corrected (R-0171) {2 * (1 + 1 / eps) * pi:.3f}"
    )


def _square(size, frequency):
    return lambda t: size * np.sign(np.sin(2 * np.pi * frequency * t))


if __name__ == "__main__":
    main()
