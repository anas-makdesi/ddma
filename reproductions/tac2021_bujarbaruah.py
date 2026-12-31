"""Bujarbaruah, Zhang, Tanaskovic, Borrelli: Adaptive MPC under Time Varying Uncertainty (IEEE TAC
2021, read as arXiv 1909.13473v4), Sec. 7: a system with an unknown push that drifts.

    python reproductions/tac2021_bujarbaruah.py              # 10 runs per setting, 30 seconds
    python reproductions/tac2021_bujarbaruah.py --runs 100   # as many as the paper, 4 minutes

The figures can't be repeated from the printed numbers; the script shows why (three checks by
hand), and then tests the statements of the section on the printed system with another gain in the
end set. No code of the authors was found.
"""

from __future__ import annotations

import argparse

import numpy as np

from ddma.core import Box, CertificateNotProven, LinearSystem, UniformNoise
from ddma.methods.drifting_offset import OffsetController, OffsetModel, OffsetPlanner

A, B = np.array([[1.2, 1.5], [0.0, 1.3]]), np.array([[0.0], [1.0]])
X, U = Box([-5.0, -2.5], [5.0, 2.5]), Box([-4.0], [4.0])
START, STEPS = np.array([-3.21, -0.25]), 20
RISK = 0.4


def model() -> OffsetModel:
    """The printed system: noise within 0.1, offset within 0.5, change within 0.05 per step."""
    noise = UniformNoise([-0.1, -0.1], [0.1, 0.1])
    s = LinearSystem(A, B, X, U, E=np.eye(2), disturbance=noise)
    return OffsetModel(s, Box([-0.5] * 2, [0.5] * 2), Box([-0.05] * 2, [0.05] * 2))


def gain(r: float) -> np.ndarray:
    """The quadratic regulator with the weights I and ``r``."""
    from scipy.linalg import solve_discrete_are

    P = solve_discrete_are(A, B, np.eye(2), np.array([[r]]))
    return -np.linalg.solve(r + B.T @ P @ B, B.T @ P @ A)


def planner(risk=None, r: float = 2.0, weight: float = 10.0) -> OffsetPlanner:
    """The printed horizon and cost (input weight 10); the gain in the end set from the input
    weight ``r``."""
    return OffsetPlanner(model(), steps=6, R=[[weight]], K=gain(r), risk=risk)


def run(p: OffsetPlanner, seed: int, adapt: bool = True) -> dict:
    """One run of 20 steps from the printed start with the printed offset (0.49, falling by 0.0395
    per step). The noise depends only on ``seed``."""
    rng, control = np.random.default_rng(seed), OffsetController(p, adapt)
    x, offset = START, np.array([0.49, 0.49])
    out = {"cost": 0.0, "outside": 0, "known": True, "width": [], "sources": set()}
    for _ in range(STEPS):
        s = control.step(x)
        out["known"] &= bool(s.known.offsets().contains(offset))
        out["width"].append(float(np.mean(np.ptp(_box(s.known), axis=0))))
        out["cost"] += float(x @ x + s.input @ p.R @ s.input)
        out["sources"].add(s.source)
        x = A @ x + B @ s.input + offset + rng.uniform(-0.1, 0.1, 2)
        out["outside"] += not X.contains(x)
        offset = offset - 0.0395
    return out


def _box(known) -> np.ndarray:
    b = known.offsets().box_hull()
    return np.array([b.lo, b.hi])


def printed_numbers() -> dict:
    """Three checks by hand of the printed example."""
    A_K = A + B @ gain(10.0)
    rest = np.linalg.solve(np.eye(2) - A_K, [0.5, 0.5])
    # worst case x_1(1) = 1.2 * (-3.21) + 1.5 * (-0.25) - 0.6; then 1.2 x_1(1) + 1.5 x_2(1) - 0.6
    # must be >= -5 although x_2(1) may be 0.6 below 1.3 * (-0.25) + u
    low = A[0] @ START - 0.6
    least = (-5 + 0.6 - A[0, 0] * low) / A[0, 1] + 0.6 - A[1] @ START
    second = A[1] @ START + least + 0.49 - 0.1
    most = float(X.hi @ X.hi + 10 * U.hi @ U.hi)
    return {"rest": rest, "least": float(least), "second": float(second), "most": most}


def starts(p: OffsetPlanner, known, cells: int) -> float:
    """The share of a grid of states from which a plan is found."""
    grid = [np.linspace(a, b, cells) for a, b in zip(X.lo, X.hi)]
    return float(np.mean([p.plan([a, b], known) is not None for a in grid[0] for b in grid[1]]))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=10)
    a = ap.parse_args(argv)
    out = {"printed": printed_numbers()}
    q = out["printed"]

    print("the printed numbers against the figures")
    print(f"  the printed gain at the constant offset (0.5, 0.5), no noise: the state rests at "
          f"x_1 = {q['rest'][0]:.2f} (limit 5)")  # fmt: skip
    for risk in (None, RISK):
        try:
            planner(risk, r=10.0)
            found = "found"
        except CertificateNotProven as exc:
            found = f"none ({exc})"
        out[f"printed end set {risk}"] = found
        print(f"  end set with the printed gain, risk {risk or 0}: {found}")
    print(f"  smallest first input that keeps x_1 >= -5 for every offset: {q['least']:.3f}; then "
          f"x_2 >= {q['second']:.2f} after one step (Fig. 2 shows about 0.15)")  # fmt: skip
    print(f"  largest cost of one step within the limits: {q['most']:.2f} (Fig. 5 shows 420)")

    print(f"ddma: end gain from input weight 2, {a.runs} runs of {STEPS} steps")
    robust = planner()
    settings = (
        ("printed cost", (("robust", robust, True), ("risk 0.4", planner(RISK), True),
                          ("robust, not learning", robust, False))),
        ("input weight 0.01", (("robust", planner(weight=0.01), True),
                               ("risk 0.4", planner(RISK, weight=0.01), True))),
    )  # fmt: skip
    for name, ways in settings:
        print(f"  {name}")
        for way, p, adapt in ways:
            r = [run(p, k, adapt) for k in range(a.runs)]
            cost = float(np.mean([s["cost"] for s in r]))
            runs = sum(s["outside"] > 0 for s in r)
            out[name, way] = {
                "cost": cost, "runs outside": runs, "steps outside": sum(s["outside"] for s in r),
                "known": all(s["known"] for s in r),
                "width": np.mean([s["width"] for s in r], axis=0),
                "sources": set().union(*(s["sources"] for s in r)),
            }  # fmt: skip
            print(f"    {way}: mean cost {cost:.1f}, runs that leave the limits {runs}")
    w = out["printed cost", "robust"]
    print(f"  the offset is always in the known set: {w['known']}; mean width of the set 1.00, "
          f"after one step {w['width'][1]:.2f}, after ten {w['width'][10]:.2f}")  # fmt: skip

    known = robust.model.start().after([0, 0], [0], [0.45, 0.45])
    out["starts"] = starts(robust, None, 9), starts(robust, known, 9)
    print(f"  grid states with a plan: {out['starts'][0]:.3f} before a measurement, "
          f"{out['starts'][1]:.3f} after one")  # fmt: skip
    return out


if __name__ == "__main__":
    main()
