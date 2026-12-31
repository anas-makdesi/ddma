"""Reproduce the examples of Yordanov et al. (TAC 2012) as presented in Belta, Yordanov and
Aydin Gol (2017): temporal-logic control of discrete-time piecewise-affine systems.

Source: `yordanov2012temporal`; the text read is the book version `belta2017formal`,
Examples 6.1, 6.2 (simulation of PWA systems) and 9.2-9.4 (control abstraction, LTL
control with and without stuttering inputs). The TAC paper itself was not readable from
here (its PDF is encrypted); its case studies are the book's Examples 9.2-9.4.

What is printed, per example: the counts of the control abstraction (input regions with
interior, those with Chebyshev radius above eps, the inputs kept after Remark 9.1, how many
are deterministic and stuttering), the regions from which a satisfying strategy exists with
and without stuttering inputs, next to the book's, and a check of the closed loop by
simulation (inputs perturbed in the open eps-ball, as in the book's simulations).

Inferred data (flagged): the region thresholds of the toggle switch (Examples 9.3, 9.4) are
not printed in the book; ddma uses x1 in {0, 20, 40, 60, 80, 90, 100} and x2 in {0, 10, 20,
35, 50, 75, 100}: the coarse bands 40/80 and 20/50 come from the specifications, the
dynamics groups of four regions split each band in its middle, which gives the stated
facts "x1 below 20 and x2 above 75" for region 10, and the two equilibria in regions 10
and 27. The region numbering (4 (3 i1 + i2) + 2 j1 + j2 + 1 for band indices i and split
indices j) is the only one consistent with all region lists of the two examples.

Run: python reproductions/tac2012_yordanov.py [--figure PATH]   (about 3 min)
"""

# ruff: noqa: E741  (l is the region index, as in the source's notation)

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ddma.core import Box, read_hoa
from ddma.core.geometry.polytope import Polytope
from ddma.methods.pwa_control import PWASystem, control_abstraction, synthesize

DATA = Path(__file__).resolve().parent / "data" / "yordanov2012"


def ranges(labels) -> str:
    """'1-4, 9, 11-12' for a sorted list of integers."""
    labels = sorted(int(v) for v in labels)
    if not labels:
        return "none"
    out, start, prev = [], labels[0], labels[0]
    for v in labels[1:] + [None]:
        if v is not None and v == prev + 1:
            prev = v
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if v is not None:
            start = prev = v
    return ", ".join(out)


# ----------------------------------------------------------------------------- Ex. 6.1, 6.2


def example_6_1():
    regions = [Polytope.from_box(Box([a], [b])) for a, b in [(1, 25), (25, 60), (60, 100)]]
    S = PWASystem(regions, [[[2.0]], [[1.5]], [[-0.5]]], [[0.0]], [[1.0], [25.0], [60.0]],
                  U=Box([0.0], [0.0]))  # fmt: skip
    x, word = np.array([[5.0]]), []
    for _ in range(11):
        word.append(int(S.region_of(x)[0]) + 1)
        x = S.step(x, [[0.0]])
    print("Example 6.1 (1-D PWA, x(0) = 5): word", " ".join(map(str, word)))
    print("  book: 1 1 1 2 3 1 2 3 2 3 2")


def example_6_2():
    hull = Polytope.from_vertices([[1, 0], [8, 1], [7, 6], [3, 8], [0, 3]])
    above1, below1 = Polytope([[1.0, -2.0]], [-1.0]), Polytope([[-1.0, 2.0]], [1.0])
    right2, left2 = Polytope([[-1.83, -1.0]], [-9.65]), Polytope([[1.83, 1.0]], [9.65])
    regions = [hull.intersection(above1).intersection(right2),
               hull.intersection(above1).intersection(left2),
               hull.intersection(below1).intersection(right2),
               hull.intersection(below1).intersection(left2)]  # fmt: skip
    A = [[[0.55, -0.5], [0.7, 0.65]], [[0.35, -0.5], [0.5, 0.15]],
         [[0.95, -0.5], [0.5, 0.65]], [[0.95, -0.5], [0.5, 0.65]]]  # fmt: skip
    c = [[3, -1], [2.5, 0], [0.5, -1.3], [3, 0]]
    S = PWASystem(regions, A, np.zeros((2, 1)), c, U=Box([0.0], [0.0]), domain=hull)
    x, word = np.array([[7.7, 2.5]]), []
    for _ in range(6):
        r = int(S.region_of(x)[0])
        word.append(str(r + 1) if r >= 0 else "Out")
        if len(word) == 6:
            break
        x = S.step(x, [[0.0]])
    print("Example 6.2 (2-D PWA, x(0) = [7.7, 2.5]): word", " ".join(word),
          f"x(5) = [{x[0, 0]:.4f}, {x[0, 1]:.4f}]")  # fmt: skip
    print("  book: 3 1 1 1 2 Out, x(5) = [0.5489, 1.2808]; which side of the cut lines is mode")
    print("  1-4 is in Fig. 6.2a only: this assignment is the only one giving the book's word")


# ----------------------------------------------------------------------------- Ex. 9.2


def tank_system() -> tuple[PWASystem, list[int]]:
    """Two tanks: 7 x 7 regions of (0, 0.7)^2; book label = 7 i2 + i1 + 1 (tank 2 level
    bins i2, tank 1 bins i1)."""
    closed = np.array([[1.0, 0.0], [0.0, 0.9635]])
    opened = np.array([[0.8281, 0.1719], [0.1719, 0.7916]])
    edges = [np.round(np.linspace(0, 0.7, 8), 12)] * 2
    S = PWASystem.from_grid(edges, lambda t: closed if (t[0] < 2 and t[1] < 2) else opened,
                            np.array([[324.6753], [0.0]]), None, Box([0.0], [5e-4]))  # fmt: skip
    labels = []
    for l in range(S.n_regions):
        i1, i2 = np.unravel_index(l, (7, 7))
        labels.append(7 * int(i2) + int(i1) + 1)
    return S, labels


def toggle_system() -> tuple[PWASystem, list[int]]:
    """Toggle switch: 6 x 6 regions of (0, 100)^2 (thresholds inferred, module docstring)."""
    e1 = [0, 20, 40, 60, 80, 90, 100]
    e2 = [0, 10, 20, 35, 50, 75, 100]
    cvals = {0: (0.92, 1.53), 1: (1.39, 1.53), 2: (0.17, 1.53), 3: (0.92, 2.90),
             4: (1.38, 2.90), 5: (0.17, 2.92), 6: (0.92, 0.15), 7: (1.41, 0.15),
             8: (0.17, 0.15)}  # fmt: skip

    def A(t):
        i1, i2 = t[0] // 2, t[1] // 2
        return np.array([[0.99, -0.03 if i1 == 1 else 0.0], [-0.02 if i2 == 1 else 0.0, 0.98]])

    def c(t):
        return np.array(cvals[3 * (t[0] // 2) + t[1] // 2])

    S = PWASystem.from_grid([e1, e2], A, np.eye(2), c, Box([-15.0, -16.0], [15.0, 16.0]))
    labels = []
    for l in range(S.n_regions):
        a, b = np.unravel_index(l, (6, 6))
        i1, j1 = divmod(int(a), 2)
        i2, j2 = divmod(int(b), 2)
        labels.append(4 * (3 * i1 + i2) + 2 * j1 + j2 + 1)
    return S, labels


def stats_line(T, book=None) -> str:
    s = T.stats
    line = (f"  input regions: {s['nonempty']} non-empty, {s['large']} with radius > eps, "
            f"{s['kept']} kept ({s['deterministic']} deterministic, {s['stuttering']} "
            f"stuttering; {s['subsets']} stuttering subsets added); regions kept "
            f"{s['regions_kept']}")  # fmt: skip
    if book:
        line += f"\n  book: {book}"
    return line


def one_step_check(T, rng, n=50) -> str:
    """Sampled check of the abstraction: states of the region, inputs in the open eps-ball
    around each abstract input; every successor must lie in a region of its set C."""
    S = T.system
    bad = total = 0
    for q in T.inputs:
        x = S.regions[q.region].sample(rng, n)
        d = rng.standard_normal((n, S.n_u))
        d *= (T.eps * 0.999 * rng.random((n, 1)) ** (1 / S.n_u)
              / np.linalg.norm(d, axis=1, keepdims=True))  # fmt: skip
        r = S.region_of(S.step(x, q.center + d))
        bad += int(np.sum((r < 0) | ~np.isin(r, sorted(q.successors))))
        total += n
    return f"  one-step check: {total} sampled (state, perturbed input) pairs, {bad} outside C"


def check_runs(C, labels, ok, rng, runs=2, steps=400) -> str:
    """Closed-loop runs from random states of every winning region; ``ok(labels_seq)``
    checks a run. Returns a summary line."""
    lab = np.asarray(labels)
    S = C.abstraction.system
    n = bad = 0
    for l in np.flatnonzero(C.winning):
        for _ in range(runs):
            x0 = S.regions[l].sample(rng, 1)[0]
            _, R, _ = C.simulate(x0, steps, rng)
            n += 1
            if np.any(R < 0) or not ok(lab[R]):
                bad += 1
    return (
        f"  closed loop: {n} runs of {steps} steps (inputs perturbed within eps), {bad} violations"
    )


def example_9_2(rng, fig=None):
    S, labels = tank_system()
    t0 = time.perf_counter()
    T = control_abstraction(S, 5e-6)
    t1 = time.perf_counter() - t0
    inv = {v: l for l, v in enumerate(labels)}
    aut = read_hoa(DATA / "tank_always_refill.hoa")
    props = {"phi1": [inv[v] for v in range(1, 8)], "phi2": [inv[v] for v in range(29, 50)]}
    print("\nExample 9.2, two tanks, eps = 5e-6, G(phi1 -> F phi2)  "
          f"[abstraction {t1:.0f} s]")  # fmt: skip
    print(stats_line(T))
    print(one_step_check(T, rng))
    for st, book in ((True, "1-48 (all except 49)"), (False, "29-48")):
        C = synthesize(T, aut, props, stuttering=st)
        win = [labels[l] for l in np.flatnonzero(C.winning)]
        print(f"  winning regions {'with' if st else 'without'} stuttering: {ranges(win)}")
        print(f"    book: {book}")

        def ok(L):
            # G(phi1 -> F phi2) on a finite run: the first phi1 visit after the last phi2
            # visit must be recent (the last 100 steps), else phi2 was not reached in time
            hit = np.flatnonzero(L >= 29)
            start = hit[-1] + 1 if hit.size else 0
            pend = np.flatnonzero(np.isin(L[start:], range(1, 8)))
            return pend.size == 0 or start + pend[0] > len(L) - 100

        print(check_runs(C, labels, ok, rng))
        if st and fig is not None:
            fig["tank"] = (S, labels, C, C.simulate([0.05, 0.05], 300, rng)[0])
    print("  region 49 is blocking (only u = 0 keeps it in X), every input of 48 may lead")
    print("  into it, and 47, 46, 45 follow recursively (Alg. 17 line 13): see literature errata")


def example_9_3_9_4(rng, fig=None):
    S, labels = toggle_system()
    t0 = time.perf_counter()
    T = control_abstraction(S, 5e-2)
    t1 = time.perf_counter() - t0
    inv = {v: l for l, v in enumerate(labels)}

    def R(vals):
        return [inv[v] for v in vals]

    print(f"\nToggle switch (Examples 9.3, 9.4), eps = 0.05  [abstraction {t1:.0f} s]")
    print(stats_line(T, "949 non-empty, 684 with radius > eps, 222 kept (42 deterministic, "
                        "109 stuttering)"))  # fmt: skip
    print(one_step_check(T, rng))
    a3 = read_hoa(DATA / "toggle_persist_avoid.hoa")
    p3 = {"phi1": R([10]), "phi2": R(range(17, 21))}
    print("Example 9.3: F G phi1 & G !phi2 (phi1 = region 10, phi2 = regions 17-20)")
    for st, book in ((True, "13-20"), (False, "all except 10")):
        C = synthesize(T, a3, p3, stuttering=st)
        lose = [labels[l] for l in np.flatnonzero(~C.winning)]
        print(f"  regions without a strategy, {'with' if st else 'without'} stuttering: "
              f"{ranges(lose)}")  # fmt: skip
        print(f"    book: {book}")
        if st and fig is not None:
            fig["9.3"] = (S, labels, C, C.simulate([70.0, 5.0], 600, rng)[0])
        if st:
            print(check_runs(C, labels, lambda L: not np.isin(L, range(17, 21)).any()
                             and bool(np.all(L[-50:] == 10)), rng, steps=600))  # fmt: skip
    a4 = read_hoa(DATA / "toggle_oscillate.hoa")
    p4 = {"phi1": R(range(9, 13)), "phi2": R(range(25, 29)), "phi3": R(range(1, 5)),
          "phi4": R(range(33, 37))}  # fmt: skip
    print("Example 9.4: G(F phi1 & F phi2 & !(phi3 | phi4))")
    for st, book in ((True, "1-4, 33-36"), (False, "all")):
        C = synthesize(T, a4, p4, stuttering=st)
        lose = [labels[l] for l in np.flatnonzero(~C.winning)]
        print(f"  regions without a strategy, {'with' if st else 'without'} stuttering: "
              f"{ranges(lose)}")  # fmt: skip
        print(f"    book: {book}")
        if st:

            def ok(L):
                if np.isin(L, list(range(1, 5)) + list(range(33, 37))).any():
                    return False
                tail = L[len(L) // 2 :]
                return bool(np.isin(tail, range(9, 13)).any() and
                            np.isin(tail, range(25, 29)).any())  # fmt: skip

            print(check_runs(C, labels, ok, rng, steps=1000))
            if fig is not None:
                fig["9.4"] = (S, labels, C, C.simulate([30.0, 40.0], 600, rng)[0])


def save_figure(fig, path):
    """Winning regions (shaded) with one closed-loop trajectory each, as Figs. 9.3a, 9.5a
    and 9.6a of the book."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"tank": "Ex. 9.2: G(phi1 -> F phi2)", "9.3": "Ex. 9.3: FG phi1 & G !phi2",
              "9.4": "Ex. 9.4: G(F phi1 & F phi2 & !(phi3 | phi4))"}  # fmt: skip
    f, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, key in zip(axes, ("tank", "9.3", "9.4")):
        S, labels, C, X = fig[key]
        for l, R in enumerate(S.regions):
            lo, hi = R.box_hull().lo, R.box_hull().hi
            ax.add_patch(plt.Rectangle(lo, *(hi - lo), fc="0.8" if C.winning[l] else "white",
                                       ec="0.5", lw=0.5))  # fmt: skip
            ax.text(*(0.5 * (lo + hi)), str(labels[l]), ha="center", va="center", fontsize=7)
        ax.plot(X[:, 0], X[:, 1], "-", color="tab:blue", lw=0.8)
        ax.plot(X[0, 0], X[0, 1], "o", color="tab:blue")
        box = S.domain.box_hull()
        ax.set_xlim(box.lo[0], box.hi[0])
        ax.set_ylim(box.lo[1], box.hi[1])
        ax.set_title(titles[key], fontsize=9)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
    f.tight_layout()
    f.savefig(path, dpi=150)
    print(f"figure saved to {path}")


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figure", default=None, help="save winning regions and trajectories here")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    fig = {} if args.figure else None
    example_6_1()
    example_6_2()
    example_9_2(rng, fig)
    example_9_3_9_4(rng, fig)
    if args.figure:
        save_figure(fig, args.figure)


if __name__ == "__main__":
    main()
