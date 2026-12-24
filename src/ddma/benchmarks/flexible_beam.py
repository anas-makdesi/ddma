"""Flexible beams with one nonlinear element, the examples of Besselink's thesis on model
reduction [besselink2012thesis], Secs. 3.7 and 4.6: large linear systems with a nonlinear part in
the loop (:class:`ddma.methods.lure_reduction.LureSystem`), not entries of the benchmark
catalogue.

The thesis prints neither the beams' data nor their matrices. The mass, the first frequency, the
damping and the positions used here are **inferred** by ddma from the printed frequency response
(Figs. 3.5 and 4.7) and the printed gains (eqs. (3.93) and (4.74)): the first beam reproduces those
gains within 1 %, the second within 1.5 %. See ``reproductions/tac2012_besselink.py``.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la

__all__ = ["beam_modes", "supported_beam", "damped_beam"]


def beam_modes(elements: int, clamped_ends: int = 1):
    """Undamped modes of a uniform Euler-Bernoulli beam of length 1, mass 1 and unit bending
    stiffness, clamped at the left end (``clamped_ends=1``) or at both (2), with cubic finite
    elements (the standard consistent mass and stiffness matrices). Returns the angular
    frequencies and a function that gives the modes' deflections at a node (1, 2, ...)."""
    if clamped_ends not in (1, 2):
        raise ValueError("clamped_ends must be 1 or 2")
    ne, h = int(elements), 1.0 / int(elements)
    n = 2 * (ne + 1)
    M, K = np.zeros((n, n)), np.zeros((n, n))
    m = (h / 420) * np.array(
        [
            [156, 22 * h, 54, -13 * h],
            [22 * h, 4 * h * h, 13 * h, -3 * h * h],
            [54, 13 * h, 156, -22 * h],
            [-13 * h, -3 * h * h, -22 * h, 4 * h * h],
        ]
    )
    k = (1 / h**3) * np.array(
        [
            [12, 6 * h, -12, 6 * h],
            [6 * h, 4 * h * h, -6 * h, 2 * h * h],
            [-12, -6 * h, 12, -6 * h],
            [6 * h, 2 * h * h, -6 * h, 4 * h * h],
        ]
    )
    for e in range(ne):
        s = slice(2 * e, 2 * e + 4)
        M[s, s] += m
        K[s, s] += k
    free = slice(2, n if clamped_ends == 1 else n - 2)
    lam, modes = la.eigh(K[free, free], M[free, free])

    def deflection(node: int) -> np.ndarray:
        if not 1 <= node <= (ne if clamped_ends == 1 else ne - 1):
            raise ValueError("no free node with this number")
        return modes[2 * (node - 1)]

    return np.sqrt(lam), deflection


def _beam_matrices(mass, f1, damping, elements, ends, n_modes, at_u, at_y, at_w):
    """Force u and deflection y at the nodes ``at_u``, ``at_y``; force v and velocity w at
    ``at_w``. States: (frequency x modal deflection, modal velocity)."""
    om, phi = beam_modes(elements, ends)
    om = om[:n_modes] / om[0] * 2 * np.pi * f1
    pu, py, pw = (phi(j)[:n_modes] / np.sqrt(mass) for j in (at_u, at_y, at_w))
    zero, W = np.zeros(n_modes), np.diag(om)
    A = np.block([[np.zeros_like(W), W], [-W, -2 * damping * W]])
    return (
        A,
        np.concatenate([zero, pu]),
        np.concatenate([zero, pw]),
        np.concatenate([py / om, zero]),
        np.concatenate([zero, pw]),
    )


def _support_gain(kappa):
    def gain(r):
        # the inverse of r = s + s^3 / 4, thesis eq. (3.92)
        return kappa * 4 / np.sqrt(3) * np.sinh(np.arcsinh(0.75 * np.sqrt(3) * r) / 3)

    return gain


def supported_beam(kappa: float = 6.0):
    """Thesis Sec. 3.7: a clamped beam (60 states) on a nonlinear viscoelastic support at its free
    end, :math:`\\dot z = -z - z^3 + w`, :math:`v = -\\kappa z`, with w the velocity of the tip. The
    incremental gain of the support is the thesis' eq. (3.92). Inferred: mass 7 kg, first frequency
    8.2 Hz (third 144 Hz, printed), 5 % modal damping, force at 0.4 and deflection at 0.7 of the
    length, 30 modes."""
    from ..methods.lure_reduction import dynamic_block, lure_system

    block = dynamic_block(
        lambda z, w: -z - z**3 + w, lambda z, w: -kappa * z, 1, [[kappa]],
        peak_gain=_support_gain(kappa), energy_gain=kappa, name="viscoelastic support",
    )  # fmt: skip
    return lure_system(
        *_beam_matrices(7.0, 144 / 17.55, 0.05, 30, 1, 30, 12, 21, 30), block,
        name="supported beam (Besselink 2012)",
    )  # fmt: skip


def damped_beam(kappa: float = 4.0):
    """Thesis Sec. 4.6: a beam clamped at both ends (60 states) with a nonlinear damper at its
    centre,
    :math:`\\dot z = -z - \\arctan(10 z) + \\kappa w`, :math:`v = -z`, whose incremental energy gain
    is :math:`\\kappa` (thesis eq. (4.73)). Its incremental peak gain is :math:`\\kappa` too, as the
    damper is the sum of a unit decay and a nondecreasing term. Inferred: mass 1.5 kg, first
    frequency 15.43 Hz, 5 % modal damping, force and deflection at 0.23 of the length, 30 modes."""
    from ..methods.lure_reduction import dynamic_block, lure_system

    block = dynamic_block(
        lambda z, w: -z - np.arctan(10 * z) + kappa * w, lambda z, w: -z, 1, [[kappa]],
        energy_gain=kappa, name="nonlinear damper",
    )  # fmt: skip
    return lure_system(
        *_beam_matrices(1.5, 15.43, 0.05, 100, 2, 30, 23, 23, 50), block,
        name="damped beam (Besselink 2012)",
    )  # fmt: skip
