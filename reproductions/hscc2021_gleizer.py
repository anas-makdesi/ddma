"""Gleizer and Mazo, "Computing the sampling performance of event-triggered control" (HSCC 2021,
read as arXiv:2103.00919), Sec. 5; "Towards traffic bisimulation of linear periodic
event-triggered controllers" (IEEE Control Systems Letters 2021, read as arXiv:2005.14504),
Sec. V; and the examples that the journal version of the first adds (Gleizer and Mazo, Nonlinear
Analysis: Hybrid Systems 2023, read as arXiv:2109.14391), recomputed with
``ddma.methods.event_triggered_traffic``.

1. HSCC 2021, table: the smallest average time between samples for five triggering conditions.
2. L-CSS 2021: the model of the controller that ends in periodic sampling, the decay rate and the
   bound on the sampling frequency. The triggering condition is printed with V in place of its
   derivative; the model of Def. 6 has 84 states here and 109 in the paper.
3. NAHS 2023: the linearised jet engine, and the system with three state variables (all columns
   that finish in about two minutes with ``--full``, otherwise the first).

Run: ``python reproductions/hscc2021_gleizer.py [--full]``.
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core.system.exponential import linear_flow
from ddma.methods.event_triggered_traffic import (
    PeriodicEventTriggering,
    decay_model,
    decrease_rate_trigger,
    mixed_traffic_model,
    relative_error_trigger,
    sampling_performance,
)

A = np.array([[0, 1], [-2, 3.0]])
B = np.array([[0], [1.0]])
#: sigma: (l, average number of checks), table of the HSCC paper, * = stopped
TABLE = {0.1: ("50*", 1.572), 0.2: ("15", 2.74), 0.3: ("26", 3.42), 0.4: ("12", 5), 0.5: ("10", 6)}
#: the same for the system with three state variables, Table 2 of the journal version
TABLE_3D = {0.1: ("1", 1), 0.4: ("8", 3), 0.5: ("6", 3), 0.8: ("5", 4)}


def hscc():
    print("1. HSCC 2021, smallest average number of checks between samples (h = 0.05)")
    for sigma, (length, printed) in TABLE.items():
        loop = PeriodicEventTriggering.from_plant(
            A, B, [[0, -5.0]], relative_error_trigger(sigma, 2), 0.05, 20
        )
        r = sampling_performance(loop)
        found = f"{float(r.cycle.average):.4f}" if r.exact else (
            f"{r.lower / loop.h:.4f} to {r.upper / loop.h:.4f}"
        )  # fmt: skip
        print(f"   sigma = {sigma}: {found}, l = {r.model.length}{'' if r.exact else '*'}, "
              f"{r.model.n_states} states, {len(r.model.undecided)} undecided "
              f"(paper {printed}, l = {length})")  # fmt: skip
        if not r.exact:
            print(f"      in time units: {r.lower:.4f} to {r.upper:.4f} (paper 0.0786 to 0.0798)")


def letter():
    print("2. L-CSS 2021 (h = 0.1, at most 6 checks, r = 0.1)")
    K, h = np.array([[1, -4.0]]), 0.1
    P, R = np.array([[1, 0.25], [0.25, 1]]), np.array([[0.5, 0.25], [0.25, 1.5]])
    loop = PeriodicEventTriggering.from_plant(
        A, B, K, decrease_rate_trigger(A, B, K, P, R, 0.8, h), h, 6
    )

    def slow(period):
        E, _, D = linear_flow(A, period, c=np.eye(2))
        return E + D @ B @ K

    root = np.linalg.inv(np.linalg.cholesky(P))
    ok = [
        t for t in range(1, 101)
        if np.linalg.eigvalsh(root @ slow(t / 100).T @ P @ slow(t / 100) @ root.T).max() <= 1
    ]  # fmt: skip
    period = max(t for t in ok if all(s in ok for s in range(1, t + 1))) / 100
    mixed = mixed_traffic_model(loop, P, 0.1, period, slow(period))
    decay = decay_model(loop, P, 0.1)
    N = int(np.ceil(np.log(0.1) / np.log(decay.contraction)))
    print(f"   factor a = {decay.contraction:.3f} (paper 0.952), largest period {period} (0.4)")
    print(f"   bisimulation: {mixed.n_states - 1} strings and the empty one, exact: {mixed.exact} "
          "(paper 219)")  # fmt: skip
    print(f"   bound on their number: 6 (6^{N} - 1) / 5 + 1 = {6 * (6.0**N - 1) / 5 + 1:.1e} "
          f"(paper 8.5e+32; its formula 6 (5^{N} - 1) / 5 = "
          f"{6 * (5.0**N - 1) / 5:.1e})")  # fmt: skip
    print(f"   T* = {decay.longest_time:.1f} (2.3), decay rate b* = {decay.decay_rate:.2f} (0.5)")
    worst = max(decay.strings, key=lambda s: len(s) / sum(s))
    print(f"   frequency at most f* = {decay.frequency_bound:.2f} (6.67), from {worst} "
          "(paper 4, 1, 1, 1, 1, 1)")  # fmt: skip
    print(f"   states of the model behind b* and f*: {decay.n_states}, exact: {decay.exact} "
          "(paper 109, not reproduced)")  # fmt: skip
    cycle = decay.smallest_average_cycle()
    print(f"   ddma: frequency at most {1 / (h * float(cycle.average)):.2f} from the smallest "
          "average cycle of the same model")  # fmt: skip
    r = sampling_performance(loop)
    print(f"   ddma: {r.describe()}, so the largest average frequency is {1 / r.lower:.2f}")


def journal(full: bool):
    print("3. NAHS 2023")
    loop = PeriodicEventTriggering.from_plant(
        [[0, -1], [0, 0]], [[0], [1]], [[1, -0.5]], relative_error_trigger(0.452, 2), 0.05, 20
    )
    r = sampling_performance(loop, 100)
    print(f"   jet engine, l = 100: {r.lower / loop.h:.3f} to {r.upper / loop.h:.3f} checks "
          "(paper 8.882 to 8.892)")  # fmt: skip
    A3 = [[0, 1, 0], [0, 0, 1], [1, -1, -1]]
    for sigma, (length, printed) in TABLE_3D.items():
        if not full and sigma > 0.1:
            break
        loop = PeriodicEventTriggering.from_plant(
            A3, [[0], [0], [1]], [[-2, -1, -1]], relative_error_trigger(sigma, 3), 0.1, 20
        )
        r = sampling_performance(loop, 8, samples=100_000)
        print(f"   three states, sigma = {sigma}: {float(r.cycle.average):g}, exact: {r.exact}, "
              f"l = {r.model.length} (paper {printed}, l = {length})")  # fmt: skip


if __name__ == "__main__":
    hscc()
    letter()
    journal("--full" in sys.argv)
