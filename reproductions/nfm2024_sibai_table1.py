"""Sibai, Huriot, Martin and Arcak, "Symmetry-based abstraction algorithm for accelerating
symbolic control synthesis" (NFM 2024, [sibai2024symmetry]), Table 1: merged states (Alg. 4)
and guided synthesis (Alg. 5) for the docking vessel of Sec. 5 and App. C, with
ddma.methods.merged_symmetry.

Set-up (App. C, completed from the authors' code, read and not run): X = [-3, 13] x
[-3, 9.5] x [0, 2 pi], 9^3 constant inputs held for tau = 3 s, disturbance [-0.01, 0.01]^3
in the vessel's frame, target [7, 10] x [0, 6.5] x [pi/3, 2 pi/3], six obstacles for every
heading (the printed list repeats X_{a,1} and misprints X_{a,4}, X_{a,5}; the code's boxes
are used). The inputs include the ends of their ranges, as in the code (the paper says cell
centres).

Two readings of the transitions:

- "source": what the authors' code does. Reachable boxes are turned with the two end
  headings of a cell only; obstacles are checked at t = 0, 1.5 and 3 s with a slack of 0.01;
  successor headings beyond 2 pi are dropped. This gives the published counts.
- "enclosed": boxes that contain every solution. The exact hull over all headings of the
  cell; obstacles checked on boxes that contain the motion over each quarter of the period
  (box at its start plus the elapsed time times the range of the velocity [elementary]);
  headings modulo 2 pi. Each change is also tried alone on the coarsest grid.

Contact: in both readings a cell that only shares an edge with an obstacle is free, but an
input whose boxes touch an obstacle is refused (as in the code, whose slack of 0.01 does the
same). The box at time 0 is the cell itself, so every cell touching an obstacle is blocked:
#CAO counts mostly such cells. "enclosed, touching allowed" refuses an input only when its
boxes overlap the inside of an obstacle.

The printed step counts are proven worst cases for the controller found; the source's |Path|
is the synthesis round in which a cell was added, printed as "round".

Not reproduced: the computation times (R-tree and polytope code on the authors' machine);
the (cell, input) pairs examined are printed instead. The strategies' random inputs and the
order in which cells are visited are not published, so the list lengths, Exp and rounds are
close to the table's but not equal.

Run:  python reproductions/nfm2024_sibai_table1.py            # grid 1, about 1 min
      python reproductions/nfm2024_sibai_table1.py --full     # all four grids
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from ddma.core import PlanarRigidSymmetry
from ddma.methods.interval_reachability import MixedMonotoneReachability
from ddma.methods.merged_symmetry import (
    OffsetBoxTransitions,
    guided_reach_avoid,
    merge_cells,
    rank_inputs,
    relative_target_points,
)
from ddma.numerics.interval import Interval

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2021_meyer_vessel as mv  # noqa: E402

TAU, PI = 3.0, np.pi
X_LO, X_HI = np.array([-3.0, -3.0, 0.0]), np.array([13.0, 9.5, 2 * PI])
T_LO, T_HI = np.array([7.0, 0.0, PI / 3]), np.array([10.0, 6.5, 2 * PI / 3])
OBSTACLES = np.array(
    [
        [[2.0, -3.0], [2.5, 3.0]],
        [[5.0, 3.5], [5.5, 9.5]],
        [[-3.0, -3.0], [0.0, 9.5]],
        [[-3.0, -3.0], [13.0, 0.0]],
        [[-3.0, 6.5], [13.0, 9.5]],
        [[10.0, -3.0], [13.0, 9.5]],
    ]
)
P = 0.01 * np.ones(3)
GRIDS = {1: (30, 30, 30), 2: (50, 50, 50), 3: (60, 70, 50), 4: (80, 100, 50)}

#: Table 1: |X*|, #CAO, #Ctr per grid
COUNTS = {1: (6580, 210, 1750), 2: (34544, 3488, 31056), 3: (58030, 850, 57180),
          4: (117340, 11840, 105500)}  # fmt: skip
#: Table 1 per (grid, strategy): |X_sym|, cache (min/average/median/max), Exp, |Path|
TABLE = {
    (1, "0"): ("-", "-", "1", "4.6/11"),
    (1, "0.5"): ("-", "-", "1", "5/13"),
    (1, "1"): ("143", "1|1.5|1|13", "1", "4.6/11"),
    (1, "2"): ("143", "1|1.5|1|12", "1", "4.6/11"),
    (1, "3"): ("35", "1|2.9|2|17", "1", "4.6/11"),
    (1, "4"): ("143", "1|1.5|1|13", "0.40", "4.6/11"),
    (1, "5"): ("143", "1|1.5|1|16", "0.40", "4.7/11"),
    (1, "6"): ("35", "1|2.9|2|17", "0.40", "4.6/11"),
    (2, "0"): ("-", "-", "1", "10.2/28"),
    (2, "0.5"): ("-", "-", "1", "10.5/30"),
    (2, "1"): ("167", "2|7.4|5|54", "1", "10.2/28"),
    (2, "2"): ("167", "1|7.3|4.5|47", "1", "10.4/30"),
    (2, "3"): ("34", "2|12.3|4|106", "1", "10.2/28"),
    (2, "4"): ("167", "2|6.7|5|37", "0.32", "10.2/29"),
    (2, "5"): ("167", "2|7.1|5|43", "0.29", "10.3/34"),
    (2, "6"): ("34", "2|11.6|4|97", "0.32", "10.2/29"),
    (3, "0"): ("-", "-", "1", "11.0/32"),
    (3, "5"): ("215", "1|7.1|4|50", "0.47", "10.3/32"),
    (4, "0"): ("-", "-", "1", "8.6/24"),
    (4, "5"): ("149", "1|12.5|8|67", "0.28", "8.4/25"),
}


# ------------------------------------------------------------------------ inputs and boxes
def gray_inputs(k: int = 9) -> np.ndarray:
    """The 9^3 inputs in the order of the authors' code (a reflected Gray code, first input
    fastest); Strategies 3 and 6 depend on the order."""
    rows, a, b = [], [0, 0, 0], [1, 1, 1]
    while True:
        rows.append(list(a))
        i = 0
        while i < 3 and not 0 <= a[i] + b[i] < k:
            b[i] = -b[i]
            i += 1
        if i == 3:
            return np.array([-0.18, -0.05, -0.1]) * (1 - 2 * np.array(rows) / (k - 1))
        a[i] += b[i]


def boxes_at(t: float, U) -> tuple[np.ndarray, np.ndarray]:
    """Boxes of the states reached from the origin at time ``t`` (mixed monotonicity with
    the book's local Jacobian bounds, as TIRA)."""
    zero = np.zeros((len(U), 3))
    if t == 0:
        return zero, zero
    return MixedMonotoneReachability(
        mv.f, mv.bounds(True), (-P, P), n_w=3, continuous=True, tau=t, rtol=1e-8, atol=1e-10
    ).box_image(zero, zero, U)


def quarter_boxes(U, k: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Position boxes that contain the motion from the origin over each of ``k`` equal
    parts of the period: the box at the start of the part plus [0, dt] times the range of
    the velocity over the headings of the part. The heading's bounds are linear in time, so
    its range over a part is the hull of the two end ranges [elementary]."""
    dt = TAU / k
    at = [boxes_at(i * dt, U) for i in range(k + 1)]
    out = []
    for (lo, hi), (lo2, hi2) in zip(at, at[1:]):
        th = Interval(np.minimum(lo[:, 2], lo2[:, 2]), np.maximum(hi[:, 2], hi2[:, 2]))
        c, s = np.cos(th), np.sin(th)
        v1, v2 = c * U[:, 0] - s * U[:, 1], s * U[:, 0] + c * U[:, 1]
        vlo = np.stack([v1.lo, v2.lo], 1) - P[:2]
        vhi = np.stack([v1.hi, v2.hi], 1) + P[:2]
        out.append((lo[:, :2] + dt * np.minimum(vlo, 0), hi[:, :2] + dt * np.maximum(vhi, 0)))
    return out


def turned(lo, hi, a, b, whole: bool):
    """Bounding box of the position boxes ``[lo, hi]`` (p, 2) turned by the angles a and b
    only, or by every angle in [a, b] (``whole``). Exact: a linear function of a box is
    largest at a corner, and a corner at distance r and angle g has x1 = r cos(g + angle),
    x2 = r sin(g + angle) [elementary]."""
    x = np.stack([lo[:, 0], lo[:, 0], hi[:, 0], hi[:, 0]], 1)
    y = np.stack([lo[:, 1], hi[:, 1], lo[:, 1], hi[:, 1]], 1)
    r, g = np.hypot(x, y), np.arctan2(y, x)
    if whole:
        t = Interval(g + a, g + b)
        c, s = np.cos(t), np.sin(t)
        ends = [(r * c.lo, r * s.lo), (r * c.hi, r * s.hi)]
    else:
        ends = [(r * np.cos(g + t), r * np.sin(g + t)) for t in (a, b)]
    pts = np.stack([np.stack(e, -1) for e in ends], 1).reshape(len(lo), -1, 2)
    return pts.min(axis=1), pts.max(axis=1)


class Grid:
    """One grid of Table 1 with its transitions in one of the readings of the module text."""

    def __init__(self, shape, U, *, whole=False, parts=False, wrap=False, slack=0.01):
        self.shape = np.array(shape)
        self.U = U
        self.h = h = (X_HI - X_LO) / self.shape
        n_h, n_p = shape[2], len(U)
        self.sub = np.stack(np.unravel_index(np.arange(np.prod(shape)), shape), axis=1)
        self.lo = X_LO + self.sub * h
        self.hi = self.lo + h
        e = 1e-9
        # cells whose interior meets an obstacle; cells inside the target
        avoid = np.zeros(len(self.sub), bool)
        for a, b in OBSTACLES:
            avoid |= ((self.lo[:, :2] < b - e) & (self.hi[:, :2] > a + e)).all(axis=1)
        self.avoid = avoid
        self.target = ((self.lo >= T_LO - e) & (self.hi <= T_HI + e)).all(axis=1) & ~avoid
        self.active = np.flatnonzero(~self.avoid & ~self.target)
        end = boxes_at(TAU, U)
        self.end = end
        during = quarter_boxes(U) if parts else [boxes_at(t, U) for t in (0.0, 1.5)]
        during = [(a[:, :2], b[:, :2]) for a, b in [*during, end]]
        first = np.zeros((n_h, n_p, 3), np.int64)
        last = np.zeros_like(first)
        free = np.ones((*shape, n_p), bool)
        corner = [X_LO[i] + np.arange(shape[i])[:, None] * h[i] for i in (0, 1)]
        for k in range(n_h):
            a, b = k * h[2], (k + 1) * h[2]
            bad = np.zeros((shape[0], shape[1], n_p), bool)
            for lo, hi in during:
                L, H = turned(lo, hi, a, b, whole)
                H = H + h[:2]  # added to the cell's lower corner
                x = [(corner[i] + L[:, i], corner[i] + H[:, i]) for i in (0, 1)]
                out = [(p < X_LO[i]) | (q > X_HI[i]) for i, (p, q) in enumerate(x)]
                bad |= out[0][:, None] | out[1][None]
                for ob in OBSTACLES:
                    hit = [
                        (p <= ob[1, i] + slack) & (q + slack >= ob[0, i])
                        for i, (p, q) in enumerate(x)
                    ]
                    bad |= hit[0][:, None] & hit[1][None]
            free[:, :, k] = ~bad
            first[k, :, :2] = np.floor(L / h[:2])
            last[k, :, :2] = np.floor(H / h[:2] + e) if whole else np.ceil(H / h[:2]) - 1
            f3 = np.floor(end[0][:, 2] / h[2])
            l3 = np.floor(end[1][:, 2] / h[2] + 1 + e) if wrap else np.ceil(end[1][:, 2] / h[2])
            if not wrap:  # the code cuts the heading range at 2 pi
                turn = np.where(f3 + k < 0, 0, n_h) - 1 - k
                l3 = np.minimum(l3, np.where(f3 + k >= n_h, l3, turn))
            first[k, :, 2], last[k, :, 2] = f3, l3
        self.T = OffsetBoxTransitions(
            shape, self.sub[:, 2], first, last, free.reshape(-1, n_p), periodic=(2,)
        )
        self.usable = np.zeros((len(self.sub), n_p), bool)
        self.usable[self.active] = self.T.all_in_rows(self.active, ~self.avoid)

    def source_order(self) -> np.ndarray:
        """Inputs by distance as in the authors' code: headings are kept in [0, 2 pi) and
        compared as numbers, so a small turn to the right counts as almost a full turn."""
        sym = PlanarRigidSymmetry(3)
        pts, empty = relative_target_points(sym, self.lo[self.active], self.hi[self.active],
                                            T_LO, T_HI)  # fmt: skip
        assert not empty.any()
        th = T_LO[2] - self.lo[self.active, 2]
        pts[:, 2] = np.where(th < 1e-9, th + 2 * PI, th)
        lo, hi = self.end[0].copy(), self.end[1].copy()
        neg = lo[:, 2] < 0
        lo[neg, 2] += 2 * PI
        hi[neg, 2] += 2 * PI
        zero = np.zeros(len(pts), int)
        order = np.zeros((len(self.sub), len(self.U)), np.int32)
        # the code asks for the distance to the small box [point, point + 0.001]
        order[self.active] = rank_inputs(pts, zero, lo[None] - 0.001, hi[None])
        return order

    def order(self) -> np.ndarray:
        """Inputs by distance with headings compared modulo 2 pi (ddma's default)."""
        pts, _ = relative_target_points(
            PlanarRigidSymmetry(3), self.lo[self.active], self.hi[self.active], T_LO, T_HI
        )
        order = np.zeros((len(self.sub), len(self.U)), np.int32)
        order[self.active] = rank_inputs(
            pts, np.zeros(len(pts), int), self.end[0][None], self.end[1][None], 2
        )
        return order

    def reach(self) -> np.ndarray:
        """The authors' neighbourhood: twice the largest travel plus one cell, in cells. A
        small turn to the right is stored as almost 2 pi, so every heading is within reach."""
        lo, hi = self.end[0].copy(), self.end[1].copy()
        neg = lo[:, 2] < 0
        lo[neg, 2] += 2 * PI
        hi[neg, 2] += 2 * PI
        travel = np.abs(lo + hi).max(axis=0) / 2
        return np.ceil(2 * (travel / self.h + 1) - 1e-9).astype(int)


# --------------------------------------------------------------------------- strategies
def run(g: Grid, strategy: str, order, seed: int = 0):
    """One strategy of Sec. 5: 0 all inputs in list order, no merged states; 0.5 the same
    with 375 random inputs; 1-3 merged states with all inputs by distance, a limited number
    of them, all in list order; 4-6 as 1-3 with the neighbourhood. Limited: the inputs in the
    merged state's list, then the nearest ones (at most 370, in batches that start at 5 (place
    of a* + 1) and grow fivefold while below 375), then 75 at random."""
    t0 = time.perf_counter()
    if strategy in ("0", "0.5"):
        kw = dict(tries=0, extra_random=375) if strategy == "0.5" else {}
        r = guided_reach_avoid(g.T, g.target, g.avoid, near=None, rng=seed, **kw)
        return None, r, time.perf_counter() - t0
    s = int(strategy)
    few = s in (2, 5)
    m = merge_cells(
        g.usable, g.target, g.avoid, order=None if s in (3, 6) else order,
        limit=375 if few else None,
    )  # fmt: skip
    kw = {}
    if few:  # batches start at 5 (place + 1) and grow fivefold; the last one is random
        n = (m.first + 1) * 5
        for _ in range(4):
            n = np.where(n * 5 < 375, n * 5, n)
        kw = dict(tries=np.where(n < 375, n, 0), extra_random=75)
    near = g.reach() if s >= 4 else None
    r = guided_reach_avoid(g.T, g.target, g.avoid, merged=m, near=near, rng=seed, **kw)
    return m, r, time.perf_counter() - t0


def lengths(r) -> str:
    n = r.score_lengths()
    return f"{n.min()}|{n.mean():.1f}|{np.median(n):g}|{n.max()}"


def row(k, g, strategy, order):
    m, r, dt = run(g, strategy, order)
    won = r.round_of > 0
    steps = r.controller.value[won]
    rounds = r.round_of[won]
    cells = [
        str(m.n_merged + 1) if m else "-",
        lengths(r) if m else "-",
        f"{np.mean(r.explored_share):.2f}" if m and int(strategy) >= 4 else "1",
        f"{rounds.mean():.1f}/{rounds.max()}",
    ]
    ref = TABLE[k, strategy]
    text = "  ".join(f"{a:>13} ({b})".ljust(28) for a, b in zip(cells, ref))
    print(
        f"  {strategy:>3}  Ctr {won.sum():>6}  {text}  steps {steps.mean():.1f}/{steps.max():.0f}"
        f"  pairs {r.pairs_examined:,}  [{dt:.1f} s]",
        flush=True,
    )
    return r


def exact_motion(x, u, w, t):
    """Solution at time ``t`` for constant input and disturbance (closed form: the heading
    turns at a constant rate, the position is the integral of the turned velocity)."""
    rate = u[:, 2] + w[:, 2]
    half = rate * t / 2
    chord = t * np.sinc(half / PI)  # sin(half) / half
    c, s = np.cos(x[:, 2] + half), np.sin(x[:, 2] + half)
    return np.stack(
        [
            x[:, 0] + chord * (c * u[:, 0] - s * u[:, 1]) + t * w[:, 0],
            x[:, 1] + chord * (s * u[:, 0] + c * u[:, 1]) + t * w[:, 1],
            x[:, 2] + rate * t,
        ],
        axis=1,
    )


def missed(g: Grid, n: int = 1_000_000, seed: int = 0) -> tuple[int, int]:
    """Exact solutions from random states of random usable (cell, input) pairs, disturbance
    [-0.01, 0.01]^3 / sqrt(2) in the plane's frame (App. C; its turns stay in the vessel
    frame's box) at its corners: how many end outside the pair's successor cells, and how
    many touch an obstacle or leave X at one of 25 instants."""
    rng = np.random.default_rng(seed)
    q = g.active[rng.integers(0, len(g.active), n)]
    p = rng.integers(0, len(g.U), n)
    keep = g.usable[q, p]
    q, p = q[keep], p[keep]
    # half of the states on the cell's faces, where a box is most easily left
    r = rng.random((len(q), 3))
    r = np.where(rng.random((len(q), 3)) < 0.5, np.round(r) * (1 - 1e-9), r)
    x = g.lo[q] + r * g.h
    w = rng.choice([-1.0, 1.0], (len(q), 3)) * 0.01 / np.sqrt(2)
    y = exact_motion(x, g.U[p], w, TAU)
    i = np.floor((y - X_LO) / g.h).astype(int)
    n3 = g.shape[2]
    f, last = g.T.first[g.T.cls[q], p], g.T.last[g.T.cls[q], p]
    d = i - g.sub[q]
    inside = ((d >= f) & (d <= last))[:, :2].all(axis=1)
    inside &= (d[:, 2] - f[:, 2]) % n3 <= last[:, 2] - f[:, 2]
    hit = np.zeros(len(q), bool)
    for t in np.linspace(0, TAU, 25):
        z = exact_motion(x, g.U[p], w, t)[:, :2]
        hit |= ((z < X_LO[:2]) | (z > X_HI[:2])).any(axis=1)
        for a, b in OBSTACLES:
            hit |= ((z > a) & (z < b)).all(axis=1)
    return int((~inside).sum()), int(hit.sum())


def counts(g: Grid) -> tuple[tuple[int, int, int], np.ndarray]:
    """(|X*|, cells with no usable input (#CAO), winning cells (#Ctr)) and the winning set:
    independent of the order in which inputs and cells are tried."""
    r = guided_reach_avoid(g.T, g.target, g.avoid)
    blocked = int((~g.usable[g.active].any(axis=1)).sum())
    return (len(g.active), blocked, int((r.round_of > 0).sum())), r.controller.domain


def table(k: int, U, strategies):
    shape = GRIDS[k]
    print(f"\nGrid {k}: {shape[0]} x {shape[1]} x {shape[2]}, source reading")
    g = Grid(shape, U)
    c, _ = counts(g)
    print(f"  |X*| {c[0]}, CAO {c[1]}, Ctr {c[2]}; Table 1: {COUNTS[k]}; same: {c == COUNTS[k]}")
    print("  columns: |X_sym|, list lengths (min/mean/median/max), Exp, round (mean/max);"
          " in brackets Table 1")  # fmt: skip
    order = g.source_order()
    for s in strategies:
        row(k, g, s, order)
    r = guided_reach_avoid(g.T, g.target, g.avoid)
    print(f"  no merged states, neighbourhood from the successor boxes: pairs {r.pairs_examined:,}")
    m = merge_cells(g.usable, g.target, g.avoid, order=g.order())
    r = guided_reach_avoid(g.T, g.target, g.avoid, merged=m)
    print(
        f"  ddma's defaults (headings modulo 2 pi, neighbourhood from the successor boxes): "
        f"|X_sym| {m.n_merged + 1}, lists {lengths(r)}, Exp {np.mean(r.explored_share):.2f}, "
        f"Ctr {(r.round_of > 0).sum()}, pairs {r.pairs_examined:,}"
    )
    return g


def readings_of(k: int, U, source: Grid, single: bool):
    shape = GRIDS[k]
    print(f"\nGrid {k}: readings of the transitions (|X*|, CAO, Ctr, |X_sym|; usable pairs; "
          "sampled solutions outside their successor cells, touching an obstacle)")  # fmt: skip
    changes = dict(whole=True, parts=True, wrap=True, slack=1e-9)
    touch = {"enclosed, touching allowed": {**changes, "slack": -1e-9}}
    readings = {"source": {}, "enclosed (all changes)": changes, **touch}
    if single:
        readings = {
            "source": {},
            "only: every heading of the cell": dict(whole=True),
            "only: obstacles between the instants": dict(parts=True),
            "only: headings modulo 2 pi": dict(wrap=True),
            "only: no slack at obstacles": dict(slack=1e-9),
            "enclosed (all changes)": changes,
            **touch,
        }
    won = {}
    for name, kw in readings.items():
        g = Grid(shape, U, **kw) if kw else source
        m = merge_cells(g.usable, g.target, g.avoid, order=g.source_order())
        c, won[name] = counts(g)
        out, hit = missed(g)
        print(f"  {name:<38} {', '.join(str(v) for v in (*c, m.n_merged + 1))}; "
              f"{int(g.usable.sum()):,}; {out}, {hit}", flush=True)  # fmt: skip
    same = np.array_equal(won["source"], won["enclosed (all changes)"])
    print(f"  the same cells win in the source and the enclosed reading: {same}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true", help="all four grids")
    ap.add_argument("--grid", type=int, choices=GRIDS, help="one grid only")
    args = ap.parse_args()
    U = gray_inputs()
    every = ("0", "0.5", "1", "2", "3", "4", "5", "6")
    for k in [args.grid] if args.grid else (GRIDS if args.full else [1]):
        g = table(k, U, every if k <= 2 else ("0", "5"))
        readings_of(k, U, g, single=k == 1)


if __name__ == "__main__":
    main()
