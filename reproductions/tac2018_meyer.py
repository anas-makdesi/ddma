"""Reproduce Section VI of Meyer, Girard, Witrant (IEEE TAC 63(6), 2018), "Compositional
abstraction and safety synthesis using overlapping symbolic models" (read as arXiv:1704.07124v2).

A ring of rooms, each with its own heater, must keep every temperature in a comfort zone.
Three abstractions: S1 centralized; S2 one subsystem per room that also models the two
neighbours; S3 one subsystem per room that models only its own temperature.

- Table I: number of cells in the domains of the three controllers, four rooms.
- Case 2: twenty rooms with [19, 21], S2 keeps every start safe, S3 none.
- Table II (times) depends on the computer: only ddma's own times are printed.
- Theorem 7 and Corollary 8 are checked numerically, as in the paper.
- Fig. 2 shows the domain of the subsystem of room 4 as a picture; its size is printed.

Checks that are not in the paper: the largest controller of the composed S2, runs of the closed
loop, and the number of the centralized case in exact integer arithmetic.

Run: python reproductions/tac2018_meyer.py          (about 10 s)
     python reproductions/tac2018_meyer.py --full   (adds S1 with 20 cells per room; about 2 min)
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np

import ddma
from ddma import RectangularPartition
from ddma.benchmarks import circular_rooms
from ddma.core import Box
from ddma.core.finite_model.finite import IndexBoxTransitions
from ddma.methods.overlapping import Decomposition, MixedMonotoneImage, overlapping_abstraction

CASE1 = Box([17, 19, 20, 20], [22, 22, 23, 22])
#: Table I: (cells per room, input values) -> domains of S1, S2, S3
PRINTED = {
    (5, 3): (525, 0, 0), (5, 4): (525, 0, 0),
    (10, 3): (8900, 8710, 0), (10, 4): (8900, 8710, 0),
    (20, 3): (145180, 143480, 0), (20, 4): (145180, 143480, 0),
}  # fmt: skip


def decompositions(n: int) -> dict[str, Decomposition]:
    """S1, S2 and S3 of Sec. VI for ``n`` rooms."""
    S2 = Decomposition(
        n, n, tuple(((i,), sorted({(i - 1) % n, i, (i + 1) % n}), (i,)) for i in range(n))
    )
    return {"S1": Decomposition.centralized(n, n), "S2": S2, "S3": S2.without_overlap()}


def abstraction(n: int, safe, cells: int, values: int, which: str):
    """One of the three abstractions of the ring with ``cells`` cells and ``values`` input values
    per room."""
    system = circular_rooms.rooms(n, safe=safe)
    X = system.state_space
    image = MixedMonotoneImage(
        lambda x, u: system.step(x, u, np.zeros((1, 0))),
        *circular_rooms.jacobian_bounds(X),
        origin="exact derivatives of the ring of rooms",
    )
    return overlapping_abstraction(
        image,
        RectangularPartition.uniform(X.lo, X.hi, [cells] * n),
        system.input_space,
        [np.linspace(0, circular_rooms.U_MAX, values)] * n,
        decompositions(n)[which],
    )


def exact_centralized(cells: int, touching_leaves: bool = False) -> int:
    """|dom(C1)| of case 1 with three input values, in integers (temperatures in units of 1/20 and
    1/20000 degrees; cells of (width of the zone)/20 or a multiple). Written without the module
    under test. ``touching_leaves``: count a step that reaches exactly the edge of the
    comfort zone as leaving it. Cells that a step only touches do not count as reached."""
    lo, hi, n = CASE1.lo.astype(np.int64), CASE1.hi.astype(np.int64), 4
    w = (hi - lo) * (20 // cells)
    q = np.stack(np.unravel_index(np.arange(cells**n), (cells,) * n), axis=1).astype(np.int64)
    low, high = 20 * lo + w * q, 20 * lo + w * (q + 1)

    def step(T, k):  # u = 0.3 k
        near = np.roll(T, 1, axis=1) + np.roll(T, -1, axis=1)
        return (55 - 27 * k) * T + 450 * near + 20 * (-45 + 1350 * k)

    edge_lo, edge_hi, W = 20000 * lo, 20000 * hi, 1000 * w
    images = [(step(low, k), step(high, k)) for k in range(3)]
    inputs = list(itertools.product(range(3), repeat=n))
    enabled = np.ones((len(q), len(inputs)), bool)
    first = np.zeros((*enabled.shape, n), np.int32)
    last = np.zeros_like(first)
    for a, k in enumerate(inputs):
        y0 = np.stack([images[k[i]][0][:, i] for i in range(n)], axis=1)
        y1 = np.stack([images[k[i]][1][:, i] for i in range(n)], axis=1)
        out = (y0 < edge_lo) | (y1 > edge_hi)
        if touching_leaves:
            out |= (y0 == edge_lo) | (y1 == edge_hi)
        enabled[:, a] = ~out.any(axis=1)
        first[:, a] = np.clip((y0 - edge_lo) // W, 0, cells - 1)
        last[:, a] = np.clip(-((edge_lo - y1) // W) - 1, 0, cells - 1)
    T = IndexBoxTransitions((cells,) * n, enabled, first, last)
    return int(T.safety(np.ones(len(q), bool)).winning.sum())


def table_1(full: bool) -> dict:
    """Table I; S1 with 20 cells per room only with ``full``."""
    print("Table I: cells in the domain of the controller (printed values in brackets)")
    print("cells  inputs   total         S1                S2                S3")
    out, times = {}, []
    for (cells, values), printed in PRINTED.items():
        row = []
        for which, p in zip(("S1", "S2", "S3"), printed):
            if which == "S1" and cells == 20 and not full:
                row.append(f"{'not run':>9} [{p}]")
                continue
            t0 = time.perf_counter()
            got = abstraction(4, CASE1, cells, values, which).safety().n_winning()
            times.append((cells, values, which, time.perf_counter() - t0))
            out[cells, values, which] = got
            row.append(f"{got:>9} [{p}]")
        print(f"{cells:>5} {values:>7} {cells**4:>7} " + " ".join(f"{c:<17}" for c in row).rstrip())
    print()
    for cells, values, which, dt in times:
        print(f"(timing) {cells} cells {values} inputs {which}: {dt:.2f} s")
    return out


def subsystem_of_room_4():
    """The set of Fig. 2, for 10 cells and 4 inputs per room (the figure states no grid)."""
    c = abstraction(4, CASE1, 10, 4, "S2").safety()
    r = c.results[3]
    print(
        f"\nFig. 2, subsystem of room 4 (models rooms 1, 3, 4): {int(r.winning.sum())} of "
        "1000 cells"
    )
    return int(r.winning.sum())


def theorem_7():
    """Thm. 7: S3 is coarser than S2, S2 coarser than S1, so what the composed coarser system can
    avoid, the finer one avoids too. Checked on all pairs of case 1, 5 cells and 3 inputs."""
    composed = {k: abstraction(4, CASE1, 5, 3, k).compose() for k in ("S1", "S2", "S3")}
    out = {}
    for fine, coarse in (("S1", "S2"), ("S2", "S3"), ("S1", "S3")):
        F, C = composed[fine], composed[coarse]
        e = C.enabled
        ok = bool(
            np.all(F.enabled[e])
            and np.all(F.first[e] >= C.first[e])
            and np.all(F.last[e] <= C.last[e])
        )
        out[fine, coarse] = ok
        print(
            f"Thm. 7: a pair that {coarse} keeps inside stays inside in {fine}, with no new "
            f"successors: {'yes' if ok else 'NO'}"
        )
    c1, c2 = (abstraction(4, CASE1, 10, 3, k).safety().domain() for k in ("S1", "S2"))
    ok = out["Cor. 8"] = bool(np.all(c1[c2]))
    print(f"Cor. 8: domain of S2 inside that of S1 (10 cells, 3 inputs): {'yes' if ok else 'NO'}")
    largest = ddma.safety(composed["S2"], np.ones(composed["S2"].n_states, bool)).domain.sum()
    print(
        f"5 cells: largest controller of the composed S2 has {int(largest)} cells, the joined one 0"
    )
    out["largest composed S2"] = int(largest)
    return out


def case_2():
    """Twenty rooms, 10 cells and 5 input values per room."""
    print("\nCase 2: 20 rooms, comfort zone [19, 21], 10 cells and 5 input values per room")
    out = {}
    for which, printed in (("S2", "all"), ("S3", "none")):
        t0 = time.perf_counter()
        c = abstraction(20, (19.0, 21.0), 10, 5, which).safety()
        out[which] = c.n_winning()
        print(f"{which}: {out[which]} of 10^20 cells (paper: {printed})")
        print(f"(timing) {which}: {time.perf_counter() - t0:.2f} s")
        if which == "S2":
            system = circular_rooms.rooms(20)
            x = np.random.default_rng(0).uniform(19.0, 21.0, size=(200, 20))
            worst = 0.0
            for _ in range(200):
                u, has = c.safe_inputs(x)
                assert has.all()
                x = np.asarray(system.step(x, u, np.zeros((1, 0))))
                worst = max(worst, float(np.max(np.abs(x - 20.0))))
            out["worst"] = worst
            print(f"200 runs of 200 steps: every temperature stays in [19, 21]: {worst <= 1.0}")
    return out


def exact(full: bool):
    """Case 1, S1, three input values, in exact arithmetic."""
    print("\nS1 with 3 input values in exact integer arithmetic")
    out = {}
    for cells in (5, 10, 20) if full else (5, 10):
        out[cells] = (exact_centralized(cells), exact_centralized(cells, touching_leaves=True))
        print(
            f"{cells} cells per room: {out[cells][0]} (paper {PRINTED[cells, 3][0]}); "
            f"{out[cells][1]} if a step to the very edge of the comfort zone counts as leaving"
        )
    return out


def main(full: bool = False) -> dict:
    """Run everything and return the numbers."""
    return {
        "table_1": table_1(full),
        "fig_2": subsystem_of_room_4(),
        "theorem_7": theorem_7(),
        "case_2": case_2(),
        "exact": exact(full),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true", help="also S1 with 20 cells per room (2 min)")
    main(ap.parse_args().full)
