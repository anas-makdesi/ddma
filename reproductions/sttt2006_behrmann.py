"""Reproduce Behrmann, Bouyer, Larsen and Pelanek (STTT 2006): zones for timed automata, made larger
with the largest numbers in comparisons from below (L) and from above (U).

Source: `behrmann2006lower`, read in full in the authors' version on 2026-12-25. Regenerated:

- Fig. 1: the number of zones no longer depends on the constant 10^6;
- Fig. 2: what may be added to one clock reading, in the four cases;
- Fig. 3: which operator gives the larger zone, on random zones, and that all stay inside the set
  that Prop. 2 allows; examples for "not convex" and "cannot be compared";
- Sec. 5: Lemmas 5 to 7 on the smaller matrices. The procedure LU-Tighten of Fig. 5 needs two
  corrections: its two conditions exchanged (as printed it forgets the guards of clocks with one
  sort of comparison), and one more step for the normal form;
- Sec. 6: the scheduling example of Fig. 6 and its n + 1 numbers per zone;
- Table 2: Fischer's protocol and CSMA/CD with all four settings but the convex hull. The source
  does not print its models, so the counts are ddma's for the models of the TChecker project; the
  gain from one column to the next is what can be compared.

Not reproduced: the counts of Table 2 number by number, its three industrial models, its run times
and memory, the convex hull column (another method, which can give false alarms).

Run: python reproductions/sttt2006_behrmann.py [--full]
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np

from ddma.methods.clock_zones import (
    EXTRAPOLATIONS,
    INF,
    Zone,
    ZoneGraph,
    extrapolate,
    reach,
    simulated,
    with_invariants,
)
from ddma.methods.timed_automata import TimedAutomaton, TimedEdge

SETTINGS = {"-n1": ("M", False), "-n2": ("M", True), "-n3": ("LU+", True)}
"""The options of Table 2: operator, numbers per location."""

PRINTED = {
    "f5": (82685, 16980, 2870), "f6": (1489230, 158220, 11484), "f7": (None, 1620542, 44142),
    "f8": (None, None, 164528), "c5": (27174, 10569, 2027), "c6": (287109, 87977, 6296),
    "c7": (None, 813924, 18205), "c8": (None, None, 50058),
}  # fmt: skip
"""Table 2, column "States" for -n1, -n2, -n3 (None: more than 15 minutes or 470 MB)."""


# --------------------------------------------------------------------------------- models


def fig1(large: int = 10**6) -> TimedAutomaton:
    """Fig. 1: y is set back every unit of time, x grows for ever."""
    return TimedAutomaton(("l", "l1", "l2"), "l", ("x", "y"), (
        TimedEdge("l", "l", "tick", "y = 1", "y"), TimedEdge("l", "l1", "a", "x >= 10"),
        TimedEdge("l", "l2", "b", f"x <= {large}")), strict=False, name="Fig. 1")  # fmt: skip


def _explore(first, moves, clocks, invariant, name) -> TimedAutomaton:
    """The automaton of the joint locations that ``moves`` finds from ``first``."""
    locations, seen, edges, inv = [first], {first}, [], {}
    for s in locations:
        if invariant(s):
            inv[s] = " and ".join(invariant(s))
        for t, event, guard, resets in moves(s):
            if t not in seen:
                seen.add(t)
                locations.append(t)
            edges.append(TimedEdge(s, t, event, " and ".join(guard), resets))
    A = TimedAutomaton(tuple(locations), first, clocks, tuple(edges), strict=False, name=name)
    return with_invariants(A, inv)


def fischer(n: int, k: int = 2, wait: int | None = None) -> TimedAutomaton:
    """Fischer's protocol for ``n`` processes (the model of TChecker's ``fischer.sh``): a process
    writes its number at most ``k`` after it saw 0 and enters when it still reads its number more
    than ``wait`` later (default ``k``). Locations: the places of all processes and the number."""
    wait = k if wait is None else wait
    x = [f"x{i + 1}" for i in range(n)]

    def moves(s):
        place, number = s
        for i, p in enumerate(place):
            options = {
                "idle": [("request", number, number == 0, (), (x[i],))],
                "request": [("wait", i + 1, True, (f"{x[i]} <= {k}",), (x[i],))],
                "wait": [("request", number, number == 0, (), (x[i],)),
                         ("critical", number, number == i + 1, (f"{x[i]} > {wait}",), ())],
                "critical": [("idle", 0, True, (), ())],
            }[p]  # fmt: skip
            for to, value, possible, guard, resets in options:
                if possible:
                    yield (*place[:i], to, *place[i + 1 :]), value, f"{to}{i + 1}", guard, resets

    def joint(s):
        for place, value, event, guard, resets in moves(s):
            yield (place, value), event, guard, resets

    def invariant(s):
        return [f"{x[i]} <= {k}" for i, p in enumerate(s[0]) if p == "request"]

    return _explore((("idle",) * n, 0), joint, tuple(x), invariant, f"Fischer {n}")


def clash(automaton) -> list:
    """The locations of Fischer's protocol with two processes in the critical section."""
    return [s for s in automaton.locations if s[0].count("critical") > 1]


def csma(n: int, length: int = 808, sigma: int = 26) -> TimedAutomaton:
    """CSMA/CD with ``n`` stations on one bus (the model of TChecker's ``csmacd.sh``; there the
    collision is told to the stations one after the other without delay, here in one step)."""
    x = [f"x{i + 1}" for i in range(n)]

    def told(station, i):  # what a collision does to a station: (new place, guard)
        if station == "wait":
            return [("wait", ()), ("retry", ())]
        limit = sigma if station == "send" else 2 * sigma
        return [("retry", (f"{x[i]} < {limit}",))]

    def moves(s):
        bus, *stations = s
        for i, p in enumerate(stations):

            def to(bus, q, i=i):
                return (bus, *stations[:i], q, *stations[i + 1 :])

            again = (f"{x[i]} < {2 * sigma}",) if p == "retry" else ()
            if p != "send" and bus == "idle":
                yield to("active", "send"), f"begin{i + 1}", again, ("y", x[i])
            if p != "send" and bus == "active":
                yield to("clash", "send"), f"begin{i + 1}", (*again, f"y < {sigma}"), ("y", x[i])
                yield to("active", "retry"), f"busy{i + 1}", (*again, f"y >= {sigma}"), (x[i],)
            if p == "send" and bus == "active":
                yield to("idle", "wait"), f"end{i + 1}", (f"{x[i]} = {length}",), ("y", x[i])
        if bus == "clash":
            for pick in itertools.product(*(told(p, i) for i, p in enumerate(stations))):
                guard = [f"y < {sigma}", *(g for _, gs in pick for g in gs)]
                yield ("idle", *(q for q, _ in pick)), "collision", guard, ("y", *x)

    def invariant(s):
        bus, *stations = s
        out = [f"y < {sigma}"] if bus == "clash" else []
        out += [f"{x[i]} <= {length}" for i, p in enumerate(stations) if p == "send"]
        return out + [f"{x[i]} < {2 * sigma}" for i, p in enumerate(stations) if p == "retry"]

    return _explore(("idle", *("wait",) * n), moves, ("y", *x), invariant, f"CSMA/CD {n}")


JOBS = ((("m1", 4), ("m2", 5)), (("m1", 3),))
"""The jobs of Fig. 6: machine and duration of each step."""


def job_shop(jobs=JOBS, deadline: int | None = None) -> TimedAutomaton:
    """Sec. 6: the jobs side by side, two of them never on one machine; clock ``xi`` for job i and
    ``t``, which is never set back. A job at step ``2 k`` waits for the machine of step k, at
    ``2 k + 1`` it runs. With ``deadline`` there is one more location, ``"in time"``, reached when
    all jobs are done and ``t <= deadline``."""
    x = [f"x{i + 1}" for i in range(len(jobs))]

    def moves(s):
        if s == "in time":
            return
        busy = {jobs[i][p // 2][0] for i, p in enumerate(s) if p % 2}
        for i, p in enumerate(s):
            if p == 2 * len(jobs[i]):
                continue
            machine, duration = jobs[i][p // 2]
            t = (*s[:i], p + 1, *s[i + 1 :])
            if p % 2:
                yield t, f"end{i + 1}", (f"{x[i]} >= {duration}",), ()
            elif machine not in busy:
                yield t, f"start{i + 1}", (), (x[i],)
        if deadline is not None and all(p == 2 * len(j) for p, j in zip(s, jobs)):
            yield "in time", "done", (f"t <= {deadline}",), ()

    return _explore((0,) * len(jobs), moves, (*x, "t"), lambda s: [], "job shop")


# ------------------------------------------------------- Sec. 5: operations on smaller matrices


def add(a, b) -> int:
    """The sum of two bounds stored as in :class:`~ddma.methods.clock_zones.Zone`."""
    return INF if a >= INF or b >= INF else a + b - ((a | b) & 1)


def close1(D, k, rows, cols):
    """Close1 of Fig. 5 over the rows and columns given."""
    for i, j in itertools.product(rows, cols):
        D[i, j] = min(D[i, j], add(D[i, k], D[k, j]))


def tighten(D, x, y, v):
    """Tighten of Fig. 5 (left)."""
    every = range(len(D))
    D[x, y] = min(D[x, y], v)
    close1(D, x, every, every)
    close1(D, y, every, every)


def lu_tighten(D, x, y, v, low, up, exchanged: bool = True, close: bool = True):
    """LU-Tighten of Fig. 5 (right) with two corrections. ``exchanged=False``: the conditions as
    printed, where "only compared from below" and "only from above" stand in each other's place.
    ``close=False``: as printed, without LU-Close1(D, 0) at the end of these two cases."""
    both = low & up
    first, second = (up - low, low - up) if exchanged else (low - up, up - low)
    if x in both and y in both:
        D[x, y] = min(D[x, y], v)
        close1(D, x, low, up)
        close1(D, y, low, up)
    if x in first:  # then y = 0
        for i in low:
            D[i, 0] = min(D[i, 0], add(D[i, x], v))
    if y in second:  # then x = 0
        for j in up:
            D[0, j] = min(D[0, j], add(v, D[y, j]))
    if close and (x in first or y in second):
        close1(D, 0, low, up)


def reset(D, x):
    """Reset of Fig. 5 (left) to the value 0."""
    D[0, x] = D[x, 0] = 1
    for y in range(1, len(D)):
        D[x, y], D[y, x] = D[0, y], D[y, 0]
    D[x, x] = 1


def lu_reset(D, x, low, up):
    """LU-Reset of Fig. 5 (right) to the value 0."""
    if x in up:
        D[0, x] = 1
    if x in low:
        D[x, 0] = 1
        for y in up - {0}:
            D[x, y] = D[0, y]
    if x in up:
        for y in low - {0}:
            D[y, x] = D[y, 0]


def elapse(D, rows):
    """Elapse and LU-Elapse of Fig. 5."""
    for x in rows:
        if x:
            D[x, 0] = INF


def project(D, low, up):
    """LU-Projection of Sec. 5: only bounds x_i - x_j with x_i compared from below, x_j from
    above. The diagonal is kept, it says nothing."""
    out = np.full_like(D, INF)
    for i, j in itertools.product(low, up):
        out[i, j] = D[i, j]
    np.fill_diagonal(out, np.diagonal(D))
    return out


def is_empty(D) -> bool:
    return bool((np.diagonal(D) < 1).any())


# ------------------------------------------------------------------------------- experiments


def closed(M):
    """Canonize of Fig. 5 (left)."""
    M, every = M.copy(), range(len(M))
    for k in every:
        close1(M, k, every, every)
    return M


def random_zone(rng, n: int = 2, size: int = 7) -> Zone:
    """A nonempty zone over ``n`` clocks: the later readings of a random one, or that itself."""
    names = tuple("xyzuvw"[:n])
    while True:
        rows = []
        for x, y in itertools.permutations((None, *names), 2):
            if rng.random() < 0.6:
                c = int(rng.integers(-size, size + 1))
                rows.append((x, y, "<=" if rng.random() < 0.7 else "<", c))
        Z = Zone.where(names, rows)
        if not Z.is_empty:
            return Z


def random_numbers(rng, names, size: int = 6) -> tuple:
    """Random L and U, sometimes none."""
    return tuple({x: None if rng.random() < 0.2 else int(rng.integers(0, size)) for x in names}
                 for _ in range(2))  # fmt: skip


def grid(n: int, top: float = 9, step: float = 0.5):
    """Clock readings on a grid."""
    return itertools.product(np.arange(0, top + step, step).tolist(), repeat=n)


def fig2() -> list:
    """The four cases of Fig. 2 with one clock: what may be added to one reading."""
    rows = []
    for name, L, U, v in (("L < v < U", 2, 6, 4), ("L < U < v", 2, 4, 6),
                          ("U < v < L", 2, 6, 4), ("U < L < v", 2, 4, 6)):  # fmt: skip
        if name.startswith("U"):
            L, U = U, L
        Z = Zone.where("x", [("x", None, "==", v)])
        points = [p for (p,) in grid(1, 9, 0.25)]
        new = [p for p in points if simulated(Z, [p], {"x": L}, {"x": U})]
        M = {"x": max(L, U)}
        old = [p for p in points if simulated(Z, [p], M, M)]
        rows.append((name, L, U, v, old, new))
    return rows


def fig3(rng, samples: int = 150) -> dict:
    """Fig. 3 on random zones over two clocks: does each arrow hold, in how many cases is it
    strict, and is everything inside the set of Prop. 2?"""
    arrows = {("M", "M+"): 0, ("M", "LU"): 0, ("M+", "LU+"): 0, ("LU", "LU+"): 0}
    out = {"arrows": arrows, "holds": True, "inside": True, "neither": 0, "again": 0}
    points = list(grid(2))
    for _ in range(samples):
        Z = random_zone(rng)
        L, U = random_numbers(rng, Z.clocks)
        E = {k: extrapolate(Z, L, U, k) for k in EXTRAPOLATIONS}
        out["holds"] &= E["M"].includes(Z)
        for a, b in arrows:
            out["holds"] &= E[b].includes(E[a])
            arrows[a, b] += not E[a].includes(E[b])
        out["neither"] += not E["M+"].includes(E["LU"]) and not E["LU"].includes(E["M+"])
        largest = E["LU+"]
        out["inside"] &= all(simulated(Z, p, L, U) for p in points if largest.contains(p))
        out["again"] += not largest.includes(extrapolate(largest, L, U, "LU+"))
    return out


def not_convex() -> tuple:
    """A zone for which the set of Def. 6 is not convex: two readings in it, the middle not."""
    Z = Zone.where("xy", [("x", "y", "==", 0)])
    L = U = {"x": 2, "y": 2}
    inside = [p for p in grid(2, 4) if simulated(Z, p, L, U)]
    for p, q in itertools.combinations(inside, 2):
        middle = tuple((a + b) / 2 for a, b in zip(p, q))
        if not simulated(Z, middle, L, U):
            return p, q, middle
    return None


def lemmas(rng, samples: int = 400, n: int = 4) -> dict:
    """Lemmas 5 to 7 on random zones: how often the two sides differ."""
    wrong = dict.fromkeys(
        (
            "Lemma 5",
            "guard",
            "guard as printed",
            "guard, conditions exchanged",
            "reset",
            "elapse",
            "canonize",
        ),
        0,
    )
    for _ in range(samples):
        D = random_zone(rng, n).matrix
        low = {0} | {i for i in range(1, n + 1) if rng.random() < 0.6}
        up = {0} | {i for i in range(1, n + 1) if rng.random() < 0.6}
        P = project(D, low, up)
        every = range(n + 1)

        wrong["Lemma 5"] += not np.array_equal(closed(P), P)
        # a guard "x <= c" exists only for clocks in up, "x >= c" only for clocks in low
        guards = [(x, 0) for x in up - {0}] + [(0, y) for y in low - {0}]
        if guards:
            x, y = guards[rng.integers(len(guards))]
            v = 2 * int(rng.integers(0, 6)) * (1 if y == 0 else -1) + int(rng.integers(2))
            full = D.copy()
            tighten(full, x, y, v)
            for name, options in (("guard", (True, True)), ("guard as printed", (False, False)),
                                  ("guard, conditions exchanged", (True, False))):  # fmt: skip
                small = P.copy()
                lu_tighten(small, x, y, v, low, up, *options)
                same = is_empty(full) == is_empty(small)
                if same and not is_empty(full):
                    same = np.array_equal(project(full, low, up), small)
                wrong[name] += not same
        x = int(rng.integers(1, n + 1))
        full, small = D.copy(), P.copy()
        reset(full, x)
        lu_reset(small, x, low, up)
        wrong["reset"] += not np.array_equal(project(full, low, up), small)
        full, small = P.copy(), P.copy()
        elapse(full, every)
        elapse(small, low)
        wrong["elapse"] += not np.array_equal(full, small)
        loose = np.where(rng.random(P.shape) < 0.3, INF, P)  # LU-form, not in normal form
        np.fill_diagonal(loose, 1)
        small = loose.copy()
        for k in low & up:
            close1(small, k, low, up)
        wrong["canonize"] += not np.array_equal(closed(loose), small)
    return wrong


def shortest(jobs=JOBS, top: int = 40) -> tuple:
    """The least whole deadline that some schedule meets, with a schedule."""
    for deadline in range(top):
        found = reach(job_shop(jobs, deadline), "in time")
        if found:
            return deadline, found.run
    return None


def numbers_kept(G: ZoneGraph) -> int:
    """The largest number of bounds in a zone beside "a clock is not negative"."""
    M = G.matrix.copy()
    M[:, range(M.shape[1]), range(M.shape[1])] = INF
    M[:, 0][M[:, 0] == 1] = INF
    return int((M < INF).sum(axis=(1, 2)).max())


def table2(name: str, limit: int = 60_000) -> tuple:
    """The number of zones of one model for -n1, -n2, -n3; None above ``limit``."""
    A = (fischer if name[0] == "f" else csma)(int(name[1:]))
    out = []
    for kind, by_location in SETTINGS.values():
        try:
            out.append(ZoneGraph(A, kind, by_location, max_states=limit).n_states)
        except MemoryError:
            out.append(None)
    return tuple(out)


def shown(v) -> str:
    return "-" if v is None else f"{v:,}"


def main(full: bool = False) -> None:
    """All results."""
    print("Fig. 1: zones at the first location, numbers for all locations together")
    for kind in EXTRAPOLATIONS:
        sizes = []
        for large in (100, 1000, 10**6):
            if kind[0] == "M" and large > 1000:
                sizes.append("(1,000,002 expected)")
                continue
            G = ZoneGraph(fig1(large), kind, by_location=False)
            sizes.append(str(int((G.location == 0).sum())))
        print(f"  {kind:3s} constant 100, 1000, 10^6: {', '.join(sizes)}")
    print(f"  a run to l1: {reach(fig1(), 'l1').run}")

    print("Fig. 2: from one reading v to the readings it can stand for (steps of 0.25 up to 9)")
    for name, L, U, v, old, new in fig2():
        print(f"  {name}, L = {L}, U = {U}, v = {v}: with M {old[0]:g} to {old[-1]:g} "
              f"({len(old)}), with L and U {new[0]:g} to {new[-1]:g} ({len(new)})")  # fmt: skip

    rng = np.random.default_rng(0)
    r = fig3(rng)
    print(f"Fig. 3 on 150 random zones: all arrows hold: {r['holds']}, "
          f"all inside the set of Prop. 2: {r['inside']}")  # fmt: skip
    print("  larger in: " + ", ".join(f"{a} to {b} {k}" for (a, b), k in r["arrows"].items()))
    print(f"  M+ and LU cannot be compared in {r['neither']}; "
          f"LU+ applied twice is larger than once in {r['again']}")  # fmt: skip
    p, q, m = not_convex()
    print(f"  the set of Def. 6 is not convex: holds {p} and {q}, not {m}")

    print("Sec. 5: operations on the smaller matrices, wrong results in 400 random cases")
    print("  " + ", ".join(f"{k}: {v}" for k, v in lemmas(rng).items()))

    print("Sec. 6: the jobs of Fig. 6")
    deadline, run = shortest()
    print(f"  shortest time {deadline}: {run}")
    G = ZoneGraph(job_shop(deadline=deadline))
    print(f"  {len(JOBS)} jobs: at most {numbers_kept(G)} bounds per zone (source: n + 1)")

    print("Table 2: zones with -n1 / -n2 / -n3; in brackets the source, for its own models")
    names = ["f3", "f4", "f5", "c3", "c4", "c5"] + ["f6", "c6", "c7"] * full
    for name in names:
        ours, theirs = table2(name), PRINTED.get(name)
        text = f" ({' / '.join(map(shown, theirs))})" if theirs else ""
        print(f"  {name}: {' / '.join(map(shown, ours))}{text}")
    for n in (3, 5):
        A = fischer(n)
        print(f"  Fischer, {n} processes: two at once in the critical section: "
              f"{bool(reach(A, clash(A)))}")  # fmt: skip
    A = fischer(2, k=2, wait=1)
    print(f"  waiting only 1: {reach(A, clash(A)).run}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="larger models of Table 2 as well")
    main(parser.parse_args().full)
