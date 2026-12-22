"""Lahijanian, Andersson, Belta, IEEE TAC 60(8), 2015: random systems, PCTL formulas (M4.7, #30).

Source: `lahijanian2015formal`, read in the authors' copy. What runs here:

1. Examples 3, 4 and 6 (Secs. V, VII): the interval model with four states.
2. Case Study 1 (Sec. VIII-A): the first partition (Fig. 4(b), (c)) and the final answers for the
   specifications 1 and 2 (Fig. 5(a), (b)), with the source's rule for the cells to split and with
   ddma's.
3. Specification 3 (Fig. 5(c)), which has a formula in a formula: as the source reads it (undecided
   cells violate the inner formula) and with both answers of the inner formula kept.
4. Case Study 2 (Sec. VIII-B): the first partition (Fig. 6(a)) and the final one (Fig. 6(b)).

The printed pictures of the final answers were read off the page at 200 x 200 points
(data/tac2015_lahijanian_figures.npz: 1 green, -1 red, 0 yellow, 9 unclear, first row at the
bottom); one point is 0.02 wide. The numbers of cells cannot agree: the source cuts polytopes along
the sets that reach a neighbour with certainty, ddma halves boxes.

Run:  python reproductions/tac2015_lahijanian.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import ddma
from ddma import benchmarks, core
from ddma.benchmarks import random_linear as rl
from ddma.methods.formula_refinement import aligned_masks, refine_for_formula
from ddma.synthesis.pctl import check_formula

SPEC1 = "P<0.05 [ X obs ]"
SPEC2 = "P>=0.90 [ !obs U des ]"
SPEC3 = "P>=0.90 [ (!obs & P<0.05 [ X obs ]) U des ]"
#: Case Study 2; the source does not say what happens outside the square, here the goal is missed
SPEC2_INSIDE = "P>=0.90 [ (!obs & inside) U des ]"
GAP = 0.05  # I_d of the source
NONE = core.FinitePointPartition([[0.0]])  # an input without effect
MODES = core.FinitePointPartition([[1.0], [2.0], [3.0]])
FIGURES = Path(__file__).parent / "data" / "tac2015_lahijanian_figures.npz"

#: Example 3: lower and upper bounds, states q0 to q3, actions a1 and a2 (rows q0 a1, q1 a1, ...)
LOWER = [[0, 0.05, 0, 0], [0, 0.12, 0.15, 0.57], [0, 0, 0.50, 0.44], [0, 0, 1, 0], [0.98, 0, 0, 0],
         [0, 0, 0, 1]]  # fmt: skip
UPPER = [[0.05, 1, 0, 0], [0, 0.23, 0.20, 0.62], [0, 0, 0.56, 0.50], [0, 0, 1, 0], [1, 0, 0.05, 0],
         [0, 0, 0, 1]]  # fmt: skip


def example_model() -> core.IntervalTransitions:
    """The model of Example 3."""
    lo, hi = np.zeros((2, 4, 2, 4))
    for (q, a), low, high in zip([(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0)], LOWER, UPPER):
        lo[q, a], hi[q, a] = low, high
    return core.IntervalTransitions.from_dense(lo, hi)


def first_cells() -> core.AdaptiveBoxPartition:
    """The 16 squares of Fig. 4(a)."""
    grid = ddma.RectangularPartition.uniform(rl.X.lo, rl.X.hi, [4, 4])
    return core.AdaptiveBoxPartition(grid)


def regions(cells) -> dict:
    """The obstacle and destination cells of Fig. 4(a), and the square."""
    sets = {"obs": [*rl.OBSTACLES.values()], "des": [*rl.DESTINATIONS.values()], "inside": rl.X}
    return aligned_masks(cells, sets)


def linear_system() -> core.StochasticSystem:
    """Case Study 1 with an input that has no effect."""
    f = core.LinearSystem(rl.A1, np.zeros((2, 1)), rl.X, NONE.set)
    noise = benchmarks.get("random_linear_lahijanian").system.law
    return core.StochasticSystem.from_nominal(f, noise)


def picture(cells, yes, no) -> list:
    """The first partition as text, x2 upwards: Y satisfied, n violated, ? undecided."""
    c = np.arange(-1.5, 2)
    text = []
    for y in c[::-1]:
        q = cells.index_of(np.stack([c, np.full(4, y)], axis=1))
        text.append(" ".join("Y" if yes[k] else "n" if no[k] else "?" for k in q))
    return text


def points(n: int = 200) -> np.ndarray:
    """The points at which the printed pictures were read."""
    g = -2 + (np.arange(n) + 0.5) / n * 4
    return np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)


def against_figure(name: str, cells, yes, no) -> str:
    """Printed areas, and the area where the printed answer and ddma's exclude each other."""
    f = np.load(FIGURES)[name].ravel()
    q = cells.index_of(points())
    area = [16 * np.mean(f == v) for v in (1, -1, 0)]
    clash = [16 * np.mean((f == 1) & no[q]), 16 * np.mean((f == -1) & yes[q])]
    return "printed: satisfied {:.2f}, violated {:.2f}, undecided {:.2f}; ".format(
        *area
    ) + "opposite answers: printed yes {:.3f}, printed no {:.3f}".format(*clash)


def report(label: str, r, seconds: float, no=None) -> None:
    """One line about a refinement."""
    no = r.result.no if no is None else no
    yes = r.result.yes
    print(
        f"  {label}: {r.cells.n_cells} cells, {r.history[-1][1]:.4f} widest gap, area "
        f"satisfied {r.volume(yes):.2f}, violated {r.volume(no):.2f}, "
        f"undecided {r.volume(~yes & ~no):.2f} (time {seconds:.1f} s)"
    )


def timed(*args, **options):
    """``(result, seconds)`` of :func:`refine_for_formula`."""
    start = time.perf_counter()
    r = refine_for_formula(*args, gap=GAP, **options)
    return r, time.perf_counter() - start


def examples() -> None:
    """Examples 3, 4 and 6."""
    m = example_model()
    sets = {"R2": np.arange(4) == 2, "R3": np.arange(4) == 3}
    for k, f, printed in (
        (3, "P<=0.40 [ X R2 ]", "[0, 0] [0.15, 0.56] [0, 1] [0, 0], yes q0 q3, ? q1 q2"),
        (
            4,
            "P>0.50 [ !R3 U<=2 R2 ]",
            "[0.1425, 0.56] [0.1845, 0.56] [1, 1] [0, 0], yes q2, ? q0 q1",
        ),
    ):
        c = check_formula(m, f, sets)
        text = " ".join(f"[{a:.4g}, {b:.4g}]" for a, b in zip(c.lower, c.upper))
        names = [" ".join(f"q{q}" for q in np.flatnonzero(v)) for v in (c.yes, c.undecided)]
        print(f"Example {k}: {text}, yes {names[0]}, ? {names[1]}")
        print(f"   printed {printed}")
    best = m.reach_avoid_probability(sets["R2"], sets["R3"], 2)
    text = " ".join(f"{v:.3g}" for v in best.lower)
    print(f"Example 6: largest guaranteed probability {text}, q1 uses a{best.policy[0, 1] + 1}")
    print("   printed 0.48 0.50 1 0, q1 uses a2")


def case_study_1() -> None:
    """Specifications 1 to 3 of Sec. VIII-A."""
    cells, system = first_cells(), linear_system()
    sets = regions(cells)
    final = {}
    for name, f, figure, printed in (
        ("1", SPEC1, "fig5a", "310 states after 88 refinements"),
        ("2", SPEC2, "fig5b", "1163 states after 371 refinements"),
    ):
        r = refine_for_formula(system, cells, NONE, f, sets, max_splits=0)
        print(f"Specification {name}, {f}: first partition")
        print("\n".join("    " + row for row in picture(cells, r.result.yes, r.result.no)))
        for label, options in (
            ("rule of the source", {"rule": "source"}),
            ("rule of ddma, 10 cells per round", {"per_round": 10}),
        ):
            r, seconds = timed(system, cells, NONE, f, sets, **options)
            report(label, r, seconds)
            print("    " + against_figure(figure, r.cells, r.result.yes, r.result.no))
        print(f"    printed: {printed}")
        final[name] = r

    print(f"Specification 3, {SPEC3}")
    read_as_source(system, cells, sets, final["2"].cells)
    r, seconds = timed(system, cells, NONE, SPEC3, sets, max_splits=1500, per_round=20)
    report("both inner answers kept, 1500 splits", r, seconds)
    print("    " + against_figure("fig5c", r.cells, r.result.yes, r.result.no))


def read_as_source(system, first, sets, cells, goal: float = 0.05) -> tuple:
    """Specification 3 with undecided inner answers read as "no" (Sec. V), from ``cells`` on: 20
    splits at a time, then the inner formula is checked again. Prints the widest gap before and
    after; returns the final result and gap."""
    start, formula = time.perf_counter(), "P>=0.90 [ (!obs & calm) U des ]"

    def run(cells, splits):
        now = {k: v[first.index_of(_centres(cells))] for k, v in sets.items()}
        inner = refine_for_formula(system, cells, NONE, SPEC1, now, max_splits=0)
        now["calm"] = inner.result.yes[:-1]
        return refine_for_formula(system, cells, NONE, formula, now, max_splits=splits, per_round=5)

    r = run(cells, 0)
    print(
        f"  undecided inner answers read as no, on the {cells.n_cells} cells of specification 2: "
        f"widest gap {r.history[-1][1]:.3f}, satisfied {r.volume(r.result.yes):.2f}"
    )
    print("    (the source: below 0.05 on its own partition of 1163 cells)")
    while r.history[-1][1] > goal:
        cells = run(cells, 20).cells
        r = run(cells, 0)
    report("the same after more splits", r, time.perf_counter() - start)
    print("    " + against_figure("fig5c", r.cells, r.result.yes, r.result.no))
    return r, r.history[-1][1]


def _centres(cells) -> np.ndarray:
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    return 0.5 * (lo + hi)


def case_study_2() -> None:
    """The switched system of Sec. VIII-B."""
    cells, system = first_cells(), benchmarks.get("random_switched_lahijanian").system
    sets = regions(cells)
    r = refine_for_formula(system, cells, MODES, SPEC2_INSIDE, sets, max_splits=0, controller=True)
    print(f"Case Study 2, {SPEC2_INSIDE}, best of three modes: first partition")
    print("\n".join("    " + row for row in picture(cells, r.result.yes, r.result.own_no)))
    r, seconds = timed(
        system, cells, MODES, SPEC2_INSIDE, sets, controller=True, per_round=20, max_splits=5000
    )
    report("rule of ddma, 20 cells per round", r, seconds, r.result.own_no)
    print("    " + against_figure("fig6b", r.cells, r.result.yes, r.result.own_no))
    print(f"    no controller at all satisfies it: area {r.volume(r.result.no):.2f}")
    print("    printed: 4489 states after 609 refinements")
    # points that the source shows red and ddma green: simulate the controller
    f, p = np.load(FIGURES)["fig6b"].ravel(), points()
    q = r.cells.index_of(p)
    disputed = np.flatnonzero((f == -1) & r.result.yes[q])
    rng = np.random.default_rng(0)
    print("    printed red, satisfied for ddma: share of 2000 runs that reach des")
    for k in disputed[:: max(1, disputed.size // 4)][:4]:
        hits = np.mean([reaches(r, p[k], sets, cells, rng) for _ in range(2000)])
        bound = r.result.lower[q[k]]
        print(f"      x = ({p[k][0]:.2f}, {p[k][1]:.2f}): {hits:.3f}, bound {bound:.3f}")


def reaches(r, x, sets, cells, rng) -> bool:
    """Whether one run with the controller found reaches a destination before an obstacle."""
    system, policy = r.abstraction.concrete, r.result.controller.policy
    for _ in range(200):
        if not np.all(rl.X.contains(x)):
            return False
        k = cells.index_of(x)
        if sets["obs"][k] or sets["des"][k]:
            return bool(sets["des"][k])
        mode = policy[r.cells.index_of(x)]
        if mode < 0:
            return False
        x = system.sample_step(rng, x, [mode + 1.0])
    return False


if __name__ == "__main__":
    examples()
    case_study_1()
    case_study_2()
