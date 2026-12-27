"""Sharifi Kolarijani and Mazo, IEEE TCNS (2018), arXiv 1503.05816v3: A formal traffic
characterization of LTI event-triggered control systems (theory register R-0277;
ddma.methods.event_cones).

The loop x1' = x2, x2' = -2 x1 + 3 x2 + u with u = x1 - 4 x2 held since the last measurement
(source, (26)). The state x is measured again when |x - xi|^2 >= 0.05 |xi|^2, xi the present
state. How long that takes depends only on the direction of x. The source cuts the directions
into 20 and 200 cones, bounds the waiting time per cone and finds the possible next cones.

Reproduced (Sec. V; the source prints two numbers, the rest is read off its figures):
- Fig. 2: all 10 lower and 10 upper bounds for 20 cones, and the precision 0.119;
- Fig. 4: the bounds for 200 cones, read off for 98 of the 100 cones per half plane;
- Fig. 5: a run of 5 seconds (its initial state is not printed; here the best fit);
- Fig. 6: the possible next cones, except for two arrows that the figure lacks;
- Sec. IV-B: the timed automaton.

Findings:
- The source's upper bounds lie on multiples of 0.01, the length of its pieces of time, although it
  searches in smaller steps. Reason: for a time inside a piece, (20) uses the matrices of its
  beginning, so it can succeed only once the condition holds there. The bounds are right, but too
  large by up to 0.01. ddma's bounds have no such step.
- Fig. 6 has no arrow from cone 6 to cone 6 (and none from 16 to 16). There must be one: the state
  (1, -0.05) of cone 6 is measured again after 0.181 s at (0.972, -0.274), still in cone 6.
- One of the 98 upper bounds of Fig. 4 is too small: cone 75 has 0.27, but its border state
  (sin 0.74 pi, cos 0.74 pi) waits 0.2702 s. The likely reason is the tolerance of the solver. With
  0.28, the next step of 0.01, the precision for 200 cones is 0.024 and not 0.021.

Run:  python reproductions/tcns2018_sharifikolarijani.py
"""

import numpy as np
from common import save

from ddma.methods.event_cones import HeldLinearLoop, cone_model, planar_cover

LOOP = HeldLinearLoop.relative_error([[0, 1], [-2, 3]], [[0], [1]], [[1, -4]], alpha=0.05)
LONGEST, PIECES, ORDER = 1.0, 100, 5  # sigma-bar, l, N_conv
#: Fig. 2, cones 1 to 10, in 1/1000 and 1/100 of a second
FIG2_LOWER = (107, 106, 107, 116, 136, 172, 241, 201, 142, 117)
FIG2_UPPER = (12, 11, 12, 14, 18, 25, 32, 32, 21, 15)
#: Fig. 4, upper ends of the bars of cones 2 to 99, in 1/100 of a second
FIG4_UPPER = (
    [12] * 6 + [11] * 16 + [12] * 9 + [13] * 5 + [14] * 4 + [15] * 3 + [16] * 3
    + [17, 17, 18, 18, 19, 19, 20, 21, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    + [32] * 5 + [31, 30, 29, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 18, 17, 17, 16, 16, 15, 15]
    + [14] * 4 + [13] * 4
)  # fmt: skip
#: Fig. 5, waiting times in 1/1000 of a second, read off to about 0.001
FIG5 = (193, 174, 159, 147, 136, 127, 120, 114, 110, 108, 108, 111, 118, 130, 149, 179, 227, 298,
        295, 242, 211, 189, 171, 157, 145, 135, 126, 119, 113, 109, 107, 108)  # fmt: skip


def direction(cones_from_x2, m=10):
    """The unit vector at an angle of so many cones, clockwise from the axis of x2."""
    a = np.asarray(cones_from_x2, float) * np.pi / m
    return np.stack([np.sin(a), np.cos(a)], axis=-1)


def printed_upper(m, step=0.001):
    """Upper bounds by Thm. 2 with the matrices exactly as printed in (20), searched in steps of
    0.001. The rest of the polynomials is below 2e-9 here and left out."""
    h = LONGEST / PIECES
    s = np.linspace(0, h, ORDER + 1)
    # coefficients in s of Phi on each piece, by interpolation
    V = np.linalg.inv(np.vander(s, increasing=True))
    L = [np.tensordot(V, [LOOP.form(j * h + r) for r in s], 1) for j in range(PIECES)]

    def positive(j, chi, G):
        S = np.cumsum(L[j] * chi ** np.arange(ORDER + 1)[:, None, None], axis=0)
        M = G @ S @ G.T
        p, q, r = M[:, 0, 0], M[:, 1, 1], M[:, 0, 1]
        return np.all((p >= 0) & (q >= 0) & (r >= -np.sqrt(np.maximum(p * q, 0))))

    out = []
    for G in planar_cover(m).generators:
        # the pieces that hold from here on up to the end
        whole = [positive(j, h, G) for j in range(PIECES)]
        first = PIECES - int(np.argmin(whole[::-1]))
        k = round(first * h / step)
        while True:  # try smaller times, inside the piece before
            j = int((k - 1) * step / h + 1e-9)  # the piece that holds this time
            if not positive(j, (j + 1) * h - (k - 1) * step, G):
                break
            k -= 1
        out.append(k * step)
    return np.array(out)


def exact(m, points=400):
    """Shortest and longest waiting time per cone, from many directions."""
    t = [LOOP.waiting_time(direction(np.linspace(i, i + 1, points), m), 0.4, 400) for i in range(m)]
    return np.array([[v.min(), v.max()] for v in t]).T


def run(x, n):
    """``n`` waiting times from each row of ``x``."""
    out = []
    for _ in range(n):
        out.append(LOOP.waiting_time(x, 0.4, 40))
        x = LOOP.step(x, 0.4, 40)
    return np.array(out).T


def main():
    models = {
        m: cone_model(LOOP, planar_cover(m), LONGEST, pieces=PIECES, order=ORDER) for m in (10, 100)
    }
    M = models[10]
    print("Fig. 2: bounds on the waiting time, cones 1 to 10 (11 to 20 are the same)")
    print("cone   source           Thm. 2 as printed   ddma               next cones")
    up = printed_upper(10)
    for i in range(10):
        succ = ", ".join(str(s + 1) for s in M.successors[i])
        print(
            f"{i + 1:4d}   {FIG2_LOWER[i] / 1000:.3f} to {FIG2_UPPER[i] / 100:.2f}"
            f"    up to {up[i]:.3f}         {M.lower[i]:.4f} to {M.upper[i]:.4f}   {succ}"
        )
    low = np.floor(M.lower[:10] * 1000).astype(int) - FIG2_LOWER
    print(
        f"upper bounds equal: {np.sum(np.rint(up * 100) == FIG2_UPPER)} of 10; lower bounds of "
        f"ddma, rounded down, above the source's by {low.min()} to {low.max()} thousandths"
    )
    source = (np.array(FIG2_UPPER) / 100 - np.array(FIG2_LOWER) / 1000).max()
    print(f"precision: source 0.119, from the figure {source:.3f}, ddma {M.precision:.4f}")
    lo, hi = exact(10)
    off = max((lo - M.lower[:10]).max(), (M.upper[:10] - hi).max())
    print(f"ddma's bounds within 0.00001 of the true extremes: {off < 1e-5}")

    fine = models[100]
    up4 = printed_upper(100)
    same = np.rint(up4[1:99] * 100).astype(int) == FIG4_UPPER
    print("\nFig. 4: 100 cones per half plane")
    print(
        f"upper bounds equal to Thm. 2 as printed: {same.sum()} of 98, other: cone "
        f"{', '.join(str(i + 2) for i in np.flatnonzero(~same))}"
    )
    wait = LOOP.waiting_time(direction([74], 100), 0.4)[0]
    print(f"cone 75: source {FIG4_UPPER[73] / 100}, but a state on its border waits {wait:.4f}")
    low4 = np.floor(fine.lower[:100] * 1000) / 1000
    print(
        f"precision: source 0.021, with 0.28 for cone 75 {(up4 - low4).max():.3f}, "
        f"ddma {fine.precision:.4f}"
    )

    start = np.linspace(8, 9, 401)
    waits = run(direction(start), len(FIG5))
    off = np.abs(waits - np.array(FIG5) / 1000).max(axis=1)
    b = int(np.argmin(off))
    x = direction(start[b])
    print("\nFig. 5: a run (initial state not printed)")
    print(
        f"best start: direction (1, {x[1] / x[0]:.2f}), {len(FIG5)} waiting times within "
        f"{off[b]:.3f} of the figure, {waits[b].sum():.2f} seconds in total"
    )
    y, inside = x[None], True
    for t in waits[b]:
        lo_x, hi_x = M.interval_of(y)
        inside &= lo_x <= t <= hi_x
        y = LOOP.step(y, 0.4, 40)
    print(f"all inside the bounds of their cones: {inside}")

    print("\nFig. 6: next cones")
    figure = {(i, j) for i in range(1, 21) for j in (i, i % 20 + 1)} - {(6, 6), (16, 16)}
    ours = {(i + 1, j + 1) for i, s in enumerate(M.successors) for j in map(int, s)}
    print(
        f"arrows: source {len(figure)}, ddma {len(ours)}; only in ddma: {sorted(ours - figure)}, "
        f"only in the source: {sorted(figure - ours)}"
    )
    x = np.array([[1.0, -0.05]])
    t, y = LOOP.waiting_time(x, 0.4)[0], LOOP.step(x, 0.4)
    print(
        f"from (1, -0.05), cone {M.cones.locate(x)[0] + 1}: after {t:.4f} seconds at "
        f"({y[0, 0]:.3f}, {y[0, 1]:.3f}), cone {M.cones.locate(y)[0] + 1}"
    )

    T = M.timed_automaton()
    print(
        f"\nTimed automaton: {len(T.locations)} locations, {len(T.edges)} edges, one clock; "
        f"it can run for ever: {not T.is_empty()}"
    )
    average = [run(direction([4.2]), 1000).mean()]
    for m, model in models.items():
        a, b = model.average_waiting_time()
        average += [a, b]
        print(f"average waiting time with {2 * m} cones: {a:.4f} to {b:.4f}")
    print(f"average in a simulation of 1000 measurements: {average[0]:.4f}")
    save(
        "tcns2018_sharifikolarijani",
        {
            "lower": M.lower,
            "upper": M.upper,
            "printed_upper": up,
            "successors": M.successors,
            "precision": {m: v.precision for m, v in models.items()},
            "average": average,
        },
    )


if __name__ == "__main__":
    main()
