"""Reproduce the 2-D example of Kloetzer and Belta (TAC 2008, Sec. VIII): LTL control of an
affine system on a polygon by control to facets.

Source: `kloetzer2008fully`, Sec. VIII, eq. (11), Figs. 2-4, read in full (author's copy) on
2026-12-21. The specification is the source's formula

    G( F(r1 & F(r2 & F r3)) & !(o1 | o2 | o3) )

over the regions r1 = q1, r2 = q20 u q21 u q29, r3 = q32, o1 = q13 u q14 u q16 u q17 u q18,
o2 = q19 u q28, o3 = q10, written with the predicates as in the source. ddma has no LTL
translator in its dependencies; the Büchi automaton is hand-written
(``data/kloetzer2008/example1.hoa``, three states, accepting when r1 is read while waiting
for it; the tests check it on words).

**Printed data corrected (literature erratum):** the source prints c10 = [-6 -4.5]^T; with it
P has 35 cells and the regions do not match the text. Fig. 2 draws the hyperplane of pi10
with positive slope through (-2, 0); c10 = [-6 4.5]^T is that line, and with it every printed
number below matches. ddma uses c10 = [-6 4.5]^T.

What is printed: the number of cells (33 in the source), the cells of every region (ddma
numbers cells in the order the source's do: cell g is q_{g+1}), the size of T_g, the cells
with a satisfying run (the source shows them in Fig. 3, without a list; ddma compares with
the cells read off the figure), the run from q15
with the source's Alg. 1 as printed (reversals allowed: prefix q15 q2, suffix of 14 cells,
the source's run exactly) and with ddma's run search without reversals (R-0084), and a
closed-loop simulation from the source's initial state x0 = [-4.17 1.19] (the centroid of
q15) along ddma's run. Finally the source's run is simulated: at its first reversal,
q23 -> q20 -> q23, the state reaches the facet of q20 and is pushed straight back into q23,
never entering q20 (R-0084; the run's other reversal is q3 -> q1 -> q3).

Run: python reproductions/tac2008_kloetzer.py   (about 10 s)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ddma.core import Box, read_hoa
from ddma.core.geometry.polytope import Polytope
from ddma.methods.facet_control import (
    AffinePolytopeSystem,
    FacetController,
    find_runs,
    generator_transition_system,
)

DATA = Path(__file__).resolve().parent / "data" / "kloetzer2008"

A = [[0.2, -0.3], [0.5, -0.5]]
B = np.eye(2)
b = [0.5, 0.5]
# P = {x : a_i^T x + b_i <= 0}, eq. (2)
A_P = np.array([[-1, 0], [1, 0], [0, -1], [0, 1], [-3, -5], [1, -1], [-1, 2.5], [-2, 2.5]], float)
B_P = np.array([-5, -7, -3, -6, -15, -7, -15, -17.5])
# predicates c_i^T x + d_i < 0, eq. (5); c10 corrected (see the module docstring)
C = np.array(
    [[0, 1], [1, -1], [4, 1], [4, -7], [-2, -1], [-1, -12], [-1, -1], [1, 0], [0, -1], [-6, 4.5]],
    float,
)
C_PRINTED_10 = np.array([-6, -4.5])
D = np.array([0, 0, 12, 34, 4, 31, 11, -3, -1.5, -12])
U = Box([-2.0, -2.0], [2.0, 2.0])
X0 = [-4.17, 1.19]

REGIONS = {
    "r1": ("p3 & p10", [1]),
    "r2": ("!p4 & p5 & p6 & p8", [20, 21, 29]),
    "r3": ("!p1 & !p6 & !p8", [32]),
    "o1": ("p4", [13, 14, 16, 17, 18]),
    "o2": ("p7", [19, 28]),
    "o3": ("p1 & !p2 & !p5 & p9", [10]),
}
OBSTACLE = "p4 | p7 | (p1 & !p2 & !p5 & p9)"
# Fig. 3 (read off the figure of the author's copy, where they are coloured: every cell except
# the obstacles q10, q13, q14, q16-q19, q28 and q11; q18 is too small to see and is an
# obstacle cell, so it cannot be initial)
PAPER_INITIAL = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31,
                 32, 33]  # fmt: skip
PAPER_RUN = ([15, 2], [1, 3, 26, 23, 20, 23, 31, 32, 30, 22, 20, 23, 26, 3])


def system() -> AffinePolytopeSystem:
    """The affine system (11) on P with U = [-2, 2]^2."""
    return AffinePolytopeSystem(A, B, b, Polytope(A_P, -B_P), U)


def q(cells) -> str:
    """Cell indices as the source's labels q1, q2, ..."""
    return " ".join(f"q{c + 1}" for c in cells)


def main():
    from ddma.core.geometry.polytope import arrangement_cells
    from ddma.core.goal.ltl import parse_ltl

    S = system()
    n_printed = len(arrangement_cells(S.P, np.vstack([C[:9], C_PRINTED_10]), D)[0])
    print(f"cells with the printed c10 = [-6 -4.5]: {n_printed} (source: 33)")
    t0 = time.perf_counter()
    T = generator_transition_system(S, C, D)
    t_tg = time.perf_counter() - t0
    print(f"cells with c10 = [-6 4.5]: {T.n_cells} (source: 33)")
    print(f"T_g: {T.n_edges} edges between cells, {int(T.self_loop.sum())} self-loops "
          f"({t_tg:.1f} s)")  # fmt: skip
    obstacle = parse_ltl(OBSTACLE)
    for name, (formula, paper) in REGIONS.items():
        cells = [g for g in T.cells_with(formula)
                 if name.startswith("o") or not obstacle.evaluate(T.label(g))]  # fmt: skip
        mark = "matches" if [c + 1 for c in cells] == paper else "DIFFERS"
        print(f"  {name} = {q(cells)} (source: {' '.join(f'q{c}' for c in paper)}; {mark})")
    g0 = T.cell_of(X0)
    centroid = T.cells[g0].vertices().mean(axis=0)
    print(f"x0 = {X0} lies in q{g0 + 1}; centroid of q{g0 + 1} = {np.round(centroid, 3)}")

    aut = read_hoa(DATA / "example1.hoa")
    paper_runs = find_runs(T, aut, allow_reversals=True)
    r = paper_runs[g0]
    same = [c + 1 for c in r.prefix] == PAPER_RUN[0] and [c + 1 for c in r.suffix] == PAPER_RUN[1]
    print("source's Alg. 1 (reversals allowed):")
    print(f"  cells with a run: {len(paper_runs)}: {q(sorted(paper_runs))}")
    verdict = "the source run" if same else "DIFFERS"
    print(f"  run from q{g0 + 1}: prefix {q(r.prefix)} | suffix {q(r.suffix)} "
          f"({len(r.prefix)} + {len(r.suffix)}; {verdict})")  # fmt: skip
    runs = find_runs(T, aut)
    r2 = runs[g0]
    print("ddma (no reversals, R-0084):")
    print(f"  cells with a run: {len(runs)}: {q(sorted(runs))}")
    fig3 = [c + 1 for c in sorted(runs)] == PAPER_INITIAL
    print(f"  initial set (10) = Fig. 3: {'matches' if fig3 else 'DIFFERS'}")
    print(f"  run from q{g0 + 1}: prefix {q(r2.prefix)} | suffix {q(r2.suffix)} "
          f"({len(r2.prefix)} + {len(r2.suffix)})")  # fmt: skip
    K = FacetController(T, runs, "G(F(r1 & F(r2 & F r3)) & !(o1 | o2 | o3))")
    n = len(r2.prefix) + 2 * len(r2.suffix)
    t, x, visited = K.simulate(X0, t_max=500.0, max_switches=n)
    want = r2.cells(n + 1)[: len(visited)]
    print(f"  closed loop from x0: {len(visited)} cells in {t[-1]:.2f} time units, "
          f"{'follows the run' if visited == want else 'DIFFERS'}; stays in P: "
          f"{bool(np.all(x @ S.P.H.T <= S.P.k + 1e-9))}")  # fmt: skip
    print(f"  guarantee: {K.guarantee.status}")
    # the source's run in closed loop
    Kp = FacetController(T, paper_runs, "")
    try:
        Kp.simulate(X0, t_max=500.0, max_switches=len(r.prefix) + len(r.suffix) + 1)
        print("source's run in closed loop: follows the run")
    except RuntimeError as err:
        import re

        g, got, want = (int(v) + 1 for v in re.findall(r"-?\d+", str(err))[:3])
        print(f"source's run in closed loop: at the step q{g} -> q{want} -> q{g} the state is "
              f"pushed back into q{got} at the facet, q{want} is never entered; guarantee of "
              f"that strategy: {Kp.guarantee.status}")  # fmt: skip


if __name__ == "__main__":
    main()
