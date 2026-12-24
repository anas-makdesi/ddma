"""Pirastehzad, van der Schaft and Besselink, "Comparison of non-deterministic linear systems by
(gamma, delta)-similarity", IEEE Trans. Autom. Control 69(12), 8617-8632, 2024 (read as
arXiv:2303.11015v2), Sec. VI, recomputed with ``ddma.methods.energy_similarity``.

The circuit M (four states) feeds a device. May the smaller circuit M' (one state) replace it? The
input is the source voltage, the disturbance the current that the device sends back.

1. The paper: M' is (0.01, 0.001)-similar to M. ddma finds an answer and a storage for these
   numbers, checked in exact arithmetic, in both directions.
2. (Not in the paper.) The smallest delta when the answer has a price eta: without a price both
   directions look perfect.
3. Figs. 5 and 6: both circuits under two sines and a surge of the current. The figures do not fit
   the printed data, but fit well when the output of M is the voltage of C3, as the text says,
   and the surge has half its printed effect (R4 and R5 swapped in Table I would do the same).

Run: ``python reproductions/tac2024_pirastehzad.py`` (needs SciPy).
"""

from __future__ import annotations

import numpy as np

from ddma.core import Box, ContinuousTime, LinearSystem
from ddma.methods.energy_similarity import energy_similarity

R1, R2, R3, R4, R5 = 10.0, 100.0, 10.0, 20.0, 10.0
C1, C2, C3, C4, L = 0.1, 0.3, 0.1, 0.5, 0.1


def _system(A, B, E, C, disturbance=True):
    def whole(n):
        return Box([-np.inf] * n, [np.inf] * n)

    return LinearSystem(
        A, B, E=E if disturbance else None, C=C, time=ContinuousTime(),
        state_space=whole(len(A)), input_space=whole(1), output_space=whole(1),
    )  # fmt: skip


def circuit(output="C2", disturbance=True):
    """M, eq. (41): voltages of C1, C2, C3 and the current of L. The printed output is the voltage
    of C2."""
    A = [
        [-1 / (R1 * C1), 0, 0, -1 / C1],
        [0, -1 / (R3 * C2), 1 / (R3 * C2), 1 / C2],
        [0, 1 / (R3 * C3), -1 / (R3 * C3), 0],
        [1 / L, -1 / L, 0, -R2 / L],
    ]
    C = {"C2": [[0.0, 1, 0, 0]], "C3": [[0.0, 0, 1, 0]]}[output]
    return _system(A, [[1 / (R1 * C1)], [0], [0], [0]], [[0], [0], [1 / C3], [0]], C, disturbance)


def replacement(disturbance=True):
    """M', eq. (42)."""
    c = C4 * (R4 + R5)
    return _system([[-1 / c]], [[1 / c]], [[R4 / c]], [[1.0]], disturbance)


def signals(surge=30.0, h=0.002):
    """u1, u2, d2 of Sec. VI on [0, 50]."""
    t = h * np.arange(round(50 / h) + 1)
    sine = np.sin(2 * np.pi * t) * (t <= 20)
    d2 = surge / (0.2 * np.sqrt(2 * np.pi)) * np.exp(-((t - 10) ** 2) / (2 * 0.2**2))
    return t, 20 * sine, 20.1 * sine, d2


def figures(output, surge, answer_weight=1e-6):
    """What Figs. 5 and 6 show: largest output, largest gap, and the current d1 found for M."""
    r = energy_similarity(
        replacement(), circuit(output), gap_weight=0.01, input_weight=0.001,
        answer_weight=answer_weight,
    )  # fmt: skip
    t, u1, u2, d2 = signals(surge)
    s = r.simulate(t, u2, u1, d2)
    d1 = s["d_a"][:, 0]
    gap = np.abs(s["y_c"] - s["y_a"]).max()
    assert s["energies"]["gap"] <= s["energies"]["total"] and gap <= s["energies"]["peak"]
    return {
        "output": s["y_c"].max(),
        "gap": gap,
        "peak": d1.max(),
        "waves": np.abs(d1[(t > 5) & (t < 8)]).max(),
        "after": d1[np.searchsorted(t, 21.0)],
    }


def item_1():
    M, M2 = circuit(), replacement()
    for name, c, a in (("M' <= M ", M2, M), ("M  <= M'", M, M2)):
        r = energy_similarity(c, a, gap_weight=0.01, input_weight=0.001)
        print(
            f"1. {name} with gamma = 0.01, delta = 0.001: yes, with answer weight eta = "
            f"{r.bound.answer_weight:.1f}"
        )


def item_2():
    M, M2 = circuit(), replacement()
    print("2. smallest delta for gamma = 0.01 (1 % slack)")
    print("   eta       M' <= M    M  <= M'")
    for eta in (1.0, 0.1, 0.01, 0.001):
        d = [
            energy_similarity(c, a, gap_weight=0.01, answer_weight=eta).bound.input_weight
            for c, a in ((M2, M), (M, M2))
        ]
        print(f"   {eta:<8g}  {d[0]:.1e}    {d[1]:.1e}")
    r = energy_similarity(replacement(False), circuit(disturbance=False), gap_weight=0.01)
    print(f"   no answer at all (no disturbances), either direction: {r.bound.input_weight:.2f}")


def item_3():
    print("3. Figs. 5, 6      largest y   largest gap   d1: peak   waves   at t = 21")
    print("   curves in PDF    19.6        3.2e-03         4.9      0.14    -0.15")
    for label, output, surge in (
        ("as printed", "C2", 30.0),
        ("output C3", "C3", 30.0),
        ("C3, half surge", "C3", 15.0),
    ):
        f = figures(output, surge)
        print(
            f"   {label:15s}  {f['output']:4.1f}        {f['gap']:.1e}       {f['peak']:5.2g}"
            f"      {f['waves']:4.2g}    {f['after']:.2f}"
        )


if __name__ == "__main__":
    item_1()
    item_2()
    item_3()
