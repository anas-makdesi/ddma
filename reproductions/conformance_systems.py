"""The two simulated systems of Lützow, Kochenderfer and Althoff 2026 (arXiv:2611.31127v1,
Sec. VI-A): a pendulum and a planar quadrotor, with their sampled targets."""

from __future__ import annotations

import numpy as np

from ddma.methods.conformant_identification import Runs, SmoothModel

DT = 0.05
G0 = 9.81


def _sin_range(lo, hi):
    """Range of the sine over intervals (elementwise)."""
    s = np.sin(np.stack([lo, hi]))
    top = np.floor((hi - np.pi / 2) / (2 * np.pi)) >= np.ceil((lo - np.pi / 2) / (2 * np.pi))
    low = np.floor((hi + np.pi / 2) / (2 * np.pi)) >= np.ceil((lo + np.pi / 2) / (2 * np.pi))
    return np.where(low, -1.0, s.min(axis=0)), np.where(top, 1.0, s.max(axis=0))


def _product(a, b):
    c = np.stack([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return c.min(axis=0), c.max(axis=0)


def pendulum(length: float = 1.0) -> SmoothModel:
    """Example 1: x = (angle, rate), u = (torque, w, v), y = angle + v;
    x1+ = x1 + dt x2 + w, x2+ = x2 + dt (torque - g / l sin x1)."""
    a = G0 / length

    def f(x, u):
        return np.stack(
            [x[:, 0] + DT * x[:, 1] + u[:, 1], x[:, 1] + DT * (u[:, 0] - a * np.sin(x[:, 0]))], 1
        )

    def derivatives(x, u):
        k = len(x)
        A = np.tile(np.array([[1.0, DT], [0.0, 1.0]]), (k, 1, 1))
        A[:, 1, 0] = -DT * a * np.cos(x[:, 0])
        B = np.tile(np.array([[0.0, 1.0, 0.0], [DT, 0.0, 0.0]]), (k, 1, 1))
        C = np.tile(np.array([[1.0, 0.0]]), (k, 1, 1))
        D = np.tile(np.array([[0.0, 0.0, 1.0]]), (k, 1, 1))
        return A, B, C, D

    def hessian_bounds(lo, hi):
        H = np.zeros((2, len(lo), 3, 5, 5))
        s = _sin_range(lo[:, 0], hi[:, 0])
        H[0, :, 1, 0, 0], H[1, :, 1, 0, 0] = DT * a * s[0], DT * a * s[1]
        return H[0], H[1]

    return SmoothModel(f, lambda x, u: x[:, :1] + u[:, 2:], derivatives, 2, 3, 1, hessian_bounds)


def quadrotor(m: float = 1.0, J: float = 0.05) -> SmoothModel:
    """x = (position, pitch, their rates), u = (two rotor commands, six w, two v)."""
    c, r = 0.5 * 1.0 * G0, 0.2
    p, q = DT * c / m, DT * c * r / J

    def f(x, u):
        s, d = u[:, 0] ** 2 + u[:, 1] ** 2, u[:, 0] ** 2 - u[:, 1] ** 2
        rate = x[:, 3:] + np.stack(
            [-p * s * np.sin(x[:, 2]), p * s * np.cos(x[:, 2]) - DT * G0, q * d], 1
        )
        return np.hstack([x[:, :3] + DT * x[:, 3:], rate]) + u[:, 2:8]

    def derivatives(x, u):
        k = len(x)
        s, sn, cs = u[:, 0] ** 2 + u[:, 1] ** 2, np.sin(x[:, 2]), np.cos(x[:, 2])
        A = np.tile(np.eye(6) + DT * np.eye(6, k=3), (k, 1, 1))
        A[:, 3, 2], A[:, 4, 2] = -p * s * cs, -p * s * sn
        B = np.zeros((k, 6, 10))
        B[:, :, 2:8] = np.eye(6)
        for i, sign in ((0, 1.0), (1, -1.0)):
            B[:, 3, i], B[:, 4, i] = -2 * p * u[:, i] * sn, 2 * p * u[:, i] * cs
            B[:, 5, i] = 2 * q * sign * u[:, i]
        C = np.tile(np.eye(2, 6), (k, 1, 1))
        D = np.tile(np.eye(2, 10, k=8), (k, 1, 1))
        return A, B, C, D

    def hessian_bounds(lo, hi):
        k = len(lo)
        H = np.zeros((2, k, 8, 16, 16))
        sn = _sin_range(lo[:, 2], hi[:, 2])
        cs = _sin_range(lo[:, 2] + np.pi / 2, hi[:, 2] + np.pi / 2)
        z1, z2 = (lo[:, 6], hi[:, 6]), (lo[:, 7], hi[:, 7])
        sq = [
            (np.where(a * b > 0, np.minimum(a * a, b * b), 0.0), np.maximum(a * a, b * b))
            for a, b in (z1, z2)
        ]
        s = (sq[0][0] + sq[1][0], sq[0][1] + sq[1][1])

        def put(o, i, j, val, factor):
            v = np.sort(np.stack([factor * val[0], factor * val[1]]), axis=0)
            for a, b in {(i, j), (j, i)}:
                H[0, :, o, a, b], H[1, :, o, a, b] = v[0], v[1]

        put(3, 2, 2, _product(s, sn), p)
        put(4, 2, 2, _product(s, cs), -p)
        for i, z in ((6, z1), (7, z2)):
            put(3, 2, i, _product(z, cs), -2 * p)
            put(4, 2, i, _product(z, sn), -2 * p)
            put(3, i, i, sn, -2 * p)
            put(4, i, i, cs, 2 * p)
        one = (np.ones(k), np.ones(k))
        put(5, 6, 6, one, 2 * q)
        put(5, 7, 7, one, -2 * q)
        return H[0], H[1]

    return SmoothModel(f, lambda x, u: x[:, :2] + u[:, 8:], derivatives, 6, 10, 2, hessian_bounds)


def simulate(target, x0, u):
    """States (M, N + 1, n_x) and outputs (M, N, n_y) of ``target``."""
    x, xs, ys = x0, [x0], []
    for k in range(u.shape[1]):
        ys.append(target.output(x, u[:, k]))
        x = target.step(x, u[:, k])
        xs.append(x)
    return np.stack(xs, 1), np.stack(ys, 1)


def nominal(system: str, M: int, N: int, rng):
    """Nominal first states and inputs, drawn as in Sec. VI-A."""

    def box(half, *shape):
        return rng.uniform(-1.0, 1.0, (*shape, len(half))) * half

    if system == "pendulum":
        u = np.zeros((M, N, 3))
        u[:, :, 0] = rng.uniform(-1, 1, (M, N))
        return box([0.3, 0.5], M), u
    u = np.zeros((M, N, 10))
    u[:, :, :2] = rng.uniform(0.9, 1.1, (M, N, 2))
    return box([1.0, 1.0, 0.2, 0.5, 0.5, 0.5], M), u


MODELS = {
    "pendulum": (pendulum(), pendulum(1.05)),
    "quadrotor": (quadrotor(), quadrotor(1.05, 0.0525)),
}
DEVIATION = {
    "pendulum": np.array([0.1, 2e-4, 5e-3]),
    "quadrotor": np.array([0.05] * 2 + [1e-4] * 3 + [5e-3] * 3 + [1e-2] * 2),
}


def draw_runs(system: str, M: int, rng, N: int = 10, scale: float = 1.0) -> Runs:
    """M runs of the target (its uncertainties multiplied by ``scale``)."""
    x0, u = nominal(system, M, N, rng)
    du = rng.uniform(-1, 1, u.shape) * DEVIATION[system] * scale
    x, y = simulate(MODELS[system][1], x0, u + du)
    return Runs(u, y, x0, x)
