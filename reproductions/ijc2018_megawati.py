"""Megawati and van der Schaft, "Bisimulation equivalence of differential-algebraic systems",
International Journal of Control 91(1), 45-56, 2018 (preprint arXiv:1512.04689), Example 1,
recomputed with :class:`ddma.core.LinearDescriptorSystem`.

Example 1 (Sec. 4) compares two systems with two states and one input:

* system 1: :math:`M_1 = \\mathrm{diag}(1, 0)`, :math:`A_1 = I`, :math:`B_1 = (0, 1)^\\top`,
  :math:`C_1 = (1\\; 1)`;
* system 2: :math:`M_2 = \\mathrm{diag}(0, 1)`, :math:`A_2 = I`, :math:`B_2 = (1, 0)^\\top`,
  :math:`C_2 = (1\\; 1)`

(the paper writes :math:`E` for :math:`M`). The paper states that both pencils are regular,
that both transfer matrices are equal, and that no bisimulation relation exists because the
consistent subsets of both systems are empty. ddma recomputes the first three facts: the
consistent subspaces (eq. (2)), regularity (Def. 3) and the transfer matrices (here
:math:`-1` at every :math:`s` that is not a pole). The last fact, "no bisimulation", needs
the bisimulation relation of the paper (Thm. 2, Algorithm 1), which comes with roadmap item
M5.11; it is listed under "Not yet reproduced" in docs/REPRODUCTION.md.

Run: ``python reproductions/ijc2018_megawati.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.core import Box, ContinuousTime, LinearDescriptorSystem

S_POINTS = (2.0, -3.0 + 1.0j, 0.5j)


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def systems():
    """The two systems of Example 1 as LinearDescriptorSystem records."""
    common = dict(A=np.eye(2), C=[[1.0, 1.0]], state_space=_free(2), input_space=_free(1))
    s1 = LinearDescriptorSystem(
        M=np.diag([1.0, 0.0]), B=[[0.0], [1.0]], time=ContinuousTime(), name="system 1", **common
    )
    s2 = LinearDescriptorSystem(
        M=np.diag([0.0, 1.0]), B=[[1.0], [0.0]], time=ContinuousTime(), name="system 2", **common
    )
    return s1, s2


def example_1() -> dict:
    """Consistent subspaces, regularity and transfer matrices of the two systems."""
    s1, s2 = systems()
    return {
        "consistent_empty": [s.consistent_basis() is None for s in (s1, s2)],
        "regular": [s.is_regular() for s in (s1, s2)],
        "transfer": np.array(
            [[complex(s.transfer_matrix(p)[0, 0]) for p in S_POINTS] for s in (s1, s2)]
        ),
    }


def main():
    out = example_1()
    print("Megawati and van der Schaft 2018, Example 1")
    for i in range(2):
        g = ", ".join(f"{z.real:.6f}" for z in out["transfer"][i])
        imag = float(np.max(np.abs(out["transfer"][i].imag)))
        print(
            f"system {i + 1}: consistent subspace empty = {out['consistent_empty'][i]}, "
            f"regular = {out['regular'][i]}, transfer matrix at s = 2, -3+1j, 0.5j: {g} "
            f"(imaginary parts below 1e-12: {imag < 1e-12})"
        )
    same = bool(np.allclose(out["transfer"][0], out["transfer"][1]))
    print(f"equal transfer matrices: {same}")
    print("paper: both regular, equal transfer matrices, both consistent subsets empty")


if __name__ == "__main__":
    main()
