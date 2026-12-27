"""Swikir and Zamani, "Compositional synthesis of finite abstractions for networks of systems: A
small-gain approach", Automatica 107, 2019 (read as arXiv:1805.06271v2), Sec. 4, recomputed with
``ddma.methods.small_gain``.

1. The error of the abstraction of a ring of heated rooms (Fig. 2, small-gain surface) with the
   gains as printed, the reason why they are too small, and the error for every rounding, which a
   run reaches. When the abstract successor may be chosen, the error stays below the grid step.
2. 1000 rooms kept in [19, 21] degrees C by one controller per room (Fig. 3), with the
   error for every rounding.
3. The fully connected network (Fig. 4, small-gain surface): the formula as printed, why its
   feedback does not contract, and a feedback that does.
4. The matrix inequality of Remark 3.7 as printed and as it must read.

Not recomputed (see docs/REPRODUCTION.md): the surfaces of the dissipativity method in Figs. 2 and
4, the values of c in Fig. 4 (not printed), the curves of Fig. 3 (start not printed), run times.

Run: ``python reproductions/automatica2019_swikir.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.benchmarks import circular_rooms as cr
from ddma.core import split_system
from ddma.methods.small_gain import (
    compose,
    max_form,
    network_error,
    network_safety,
    sum_form_error,
    worst_cycle,
)
from ddma.numerics.certificates import CertificateError

ETAS = (1e-3, 1e-2, 1e-1)


def ring(n):
    return [((i - 1) % n, (i + 1) % n) for i in range(n)]


def rooms_error():
    a = 1 - 2 * cr.A - cr.B  # the largest own coefficient (heater off)
    print("1. rooms, error of the network (gains as printed: gamma_int(s) = alpha s)")
    for n in (3, 30, 1000):
        row = []
        for eta in ETAS:
            f = max_form(1 - a, cr.A, eta)
            row.append(compose([f] * n, ring(n), scaling="identity").precision())
        print(f"   n = {n:4d}: " + "  ".join(f"eta {e:g}: {v:.6f}" for e, v in zip(ETAS, row)))
    print(f"   formula 2.02 eta / (1 - a) = {2.02 / (1 - a):.4f} eta")
    f = max_form(1 - a, 2 * cr.A, 1.0)
    gain = f.rho_int.coeff
    print(f"   with two neighbours |a w_1 + a w_2| <= 2 alpha |w|: the gain is {gain:.3f} > 1")
    try:
        compose([f] * 3, ring(3))
    except CertificateError as e:
        print(f"   {e}")
    J = cr.jacobian_bounds(cr.rooms(3).state_space)
    e = network_error(*J, 2.0)[0]  # grid step 2, so rounding by at most 1
    best = min(
        network_error(*J, 2.0, bound="max", lam=lam, psi=0.9999)[0]
        for lam in np.linspace(0.02, 0.049, 30)
    )
    print(f"   for every rounding: {e:.4f} eta (sum form); best max form found {best:.4f} eta")
    x, xh = np.full(1000, 20.0), np.full(1000, 20.0)
    eta = 0.01
    step = cr.rooms(1000).step
    zero = np.zeros((1, 1000))
    for _ in range(400):  # every rounding goes the same way
        x, xh = step(x[None], zero, None)[0], step(xh[None], zero, None)[0] + eta
    print(f"   heaters off, 1000 rooms: the error grows to {np.abs(x - xh).max() / eta:.4f} eta")
    x, xh, worst = np.full(1000, 20.0), np.full(1000, 20.0), 0.0
    for _ in range(400):  # the grid point next to the image that suits the real state
        x, y = step(x[None], zero, None)[0], step(xh[None], zero, None)[0]
        k = np.where(x >= y, np.ceil(y / eta), np.floor(y / eta))
        xh = eta * k
        worst = max(worst, np.abs(x - xh).max())
    print(f"   the same with chosen abstract successors: below 1 eta: {worst < eta}")


def control(n=1000, steps=200):
    system = cr.rooms(n)
    X, J = system.state_space, cr.jacobian_bounds(system.state_space)

    def f(x, u):
        return system.step(x, u, None)

    net = split_system(system, depends=np.maximum(np.abs(J[0]), np.abs(J[1])))
    print(f"2. {n} rooms, one controller per room")
    for h in (0.01, 0.02):
        c = network_safety(net, *J, X, system.input_space, h, 61, symmetric=True)
        p = c.parts[0]
        print(
            f"   grid step {h}: error {c.error[0]:.4f}, {int(p.winning.sum())} of "
            f"{len(p.points)} grid points per room win, [{p.points[p.winning].min():.3f}, "
            f"{p.points[p.winning].max():.3f}]"
        )
        top = p.points[p.winning].max() + c.error[0]
        print(f"   controlled set: every temperature in [19, {top:.4f}]")
        x = np.random.default_rng(0).uniform(19 + 1e-9, top - 1e-9, (1, n))
        assert c.contains(x).all()
        low, high = 99.0, 0.0
        for _ in range(steps):
            x = f(x, c.control(x))
            low, high = min(low, x.min()), max(high, x.max())
        assert 19 <= low and high <= 21
        print(f"   {steps} steps from random temperatures in it: always in [{low:.3f}, {high:.3f}]")


def fully_connected(n=1000):
    a, d = 0.9, 0.1 / (n - 1)  # tau (n - 1) = 0.1: A has 0.9 on the diagonal and d elsewhere
    print("3. fully connected network, a = 0.9")
    for c in (0.96, 1.0, 1.4, 1.8):
        rate = 1 + a - c
        away = abs(a - c + np.cos(np.pi))
        print(
            f"   c = {c}: printed rate {rate:.2f}, error {2.02 / (1 - rate):7.3f} eta; true slope "
            f"at x = pi: {away:.2f}"
        )
    print("   for every allowed c (0.95 < c < 1.9) the slope at pi is above 1: no contraction")
    c = a
    G = np.full((n, n), d)
    np.fill_diagonal(G, abs(a - c))
    e = sum_form_error(G, np.ones(n)).max()
    print(f"   H(x) = -c x - sin x with c = {c}: rate {abs(a - c):.1f}, error {e:.4f} eta")
    print(f"   worst cycle of its gains in max form: {worst_cycle(G * (n - 1)):.3f}")


def remark_3_7():
    A, kappa, theta = 1.1, 0.9, 1.0
    for name, corner in (("printed", 1 + 2 * theta), ("corrected", 1 / (1 + 2 * theta))):
        low = np.linalg.eigvalsh([[kappa, A], [A, corner]])[0]
        print(f"4. x+ = 1.1 x without input, {name} inequality: smallest eigenvalue {low:.3f}")
    print(f"   (3.6) asks {(1 + 2 * theta) * A**2:.2f} <= {kappa}: false")


if __name__ == "__main__":
    rooms_error()
    control()
    fully_connected()
    remark_3_7()
