"""Coogan and Arcak, HSCC 2015, Sec. 5.2: traffic signal control from a temporal-logic
specification, recomputed with ``ddma.methods.mixed_monotone`` and ``ddma.synthesis.omega``.

**What the source reports.** On the traffic network of Fig. 5 (8 links, 2 signals, the model
(41)-(50) and the parameters of Sec. 5.2), the source builds a finite abstraction on 3,600
cells (43.8 s), encodes the specification

    "infinitely often, the cross streets on links 5 and 6 are actuated, AND infinitely
    often, the cross streets on links 7 and 8 are actuated, AND eventually, the queue
    lengths on links 2 and 3 are each less than 40 vehicles and remain so for all future
    time, AND whenever the queue on link 1 exceeds 40 vehicles, it eventually is less than
    30 vehicles, AND whenever the queue on link 4 exceeds 40 vehicles, it eventually is less
    than 30 vehicles"

in a deterministic Rabin automaton with 46 states, solves a Rabin game, obtains a controller
"guaranteed to satisfy the specification", and plots one closed-loop trajectory (Fig. 6)
"where we assume the maximum number of allowed vehicles enters the network in each time
step", which satisfies it. It prints no winning set, no grid and no initial state.

**ddma's version.**

- *Specification.* In LTL (Spot syntax, `duretlutz2026spot`), with ddma's proposition names:
  ``GF ns1 & GF ns2 & FG q23 & G(h1 -> F l1) & G(h4 -> F l4)``, where ``ns1`` (``ns2``)
  holds when the left (right) signal actuates its cross streets, i.e. links 5, 6 (7, 8)
  (input propositions: mode m_v = 0 in (50)); ``q23``: x2 <= 40 and x3 <= 40; ``h1``:
  x1 >= 40; ``l1``: x1 <= 30; ``h4``, ``l4`` the same for link 4. Strict inequalities are
  read as closed sets, because ddma's sets and cells are closed; "exceeds 40" is read as
  x >= 40, which only adds obligations, and "less than 30/40" as <= 30/40, which differs
  from the source only on the hyperplanes x = 30, x = 40 (a reading of ddma, stated here).
- *Automaton.* :func:`traffic_automaton` builds a deterministic automaton by hand with 16
  states and one Rabin pair (acceptance ``Fin(0) & Inf(1)``): two bits record a pending
  obligation of link 1 / link 4 (set by h, cleared by l), and a counter cycles through the
  four "infinitely often" targets ns1, ns2, "link 1 not pending", "link 4 not pending"
  (the usual degeneralization); colour 1 marks the counter's wrap, colour 0 a letter
  without q23. (State 13, link 1 pending, link 4 not, counter at 3, is unreachable: the
  counter arrives at 3 with link 1 not pending and stays at 3 only while link 4 is
  pending; harmless.) It is stored as
  ``src/ddma/benchmarks/data/automata/coogan2015_traffic.hoa``; the CI job
  ``spot-crosscheck`` checks with Spot's ``autfilt --equivalent-to`` that it accepts
  exactly the words of the formula. (The source's 46-state automaton came from another
  translator; any deterministic automaton for the formula gives the same game value.)
- *Domain.* The source's X = [0, x_crit] is not invariant (Sec. 5.2 of the method page):
  under the disturbance box "8 vehicles on links 5 and 6", every step adds 8 vehicles to
  link 5 while at most c_5 = 5 leave, so link 5 grows by at least 3 per step whatever the
  signals do and **no controller keeps the state in X**. On X the honest game has an empty
  winning set. For the entry links 5-8, x_crit enters no equation (their supply is never
  used: nothing flows into them), so ddma gives them the domain [0, inf], in the
  coordinates z_l = 1 - exp(-x_l / c_l) in [0, 1] (z = 1 stands for x = inf; an increasing
  change of coordinates, so the sign pattern of Prop. 3 and the decomposition of Prop. 1
  carry over [elementary]). Links 1-4 keep [0, x_crit] and pairs whose image leaves it are
  disabled (ddma's default): the controller must also keep links 1-4 in range.
- *Grid.* The source does not print its grid. ddma uses 5 x 6 x 12 x 10 cells on links 1-4
  (widths 10, 10, 5, 5; the thresholds 30 and 40 are faces) and one cell for each of links
  5-8: 3,600 cells, as in the source. Of the eight 3,600-cell grids with faces at the
  thresholds that ``--grids`` tries, this is the only one with a non-empty winning set (the
  others, including the 10 x 6 x 6 x 10 grid of ``hscc2015_coogan.py``, give none); the
  14,400-cell grid of width 5 wins from 98.3 % of the cells.
- *Game.* Product of the abstraction and the automaton, solved by
  :func:`ddma.synthesis.games.solve_emerson_lei` (McNaughton-Zielonka recursion on the Zielonka
  tree;
  `zielonka1998`); the Rabin condition gives a positional strategy on the product
  (`dziembowski1997memory`), i.e. a controller with the automaton state as memory.
- *Fig. 6.* A closed-loop run of the concrete model under the controller with the maximal
  arrivals, the disturbance box changing every step in turn (7 on links 1 and 3, then 8 on
  links 5 and 6, then 8 on links 7 and 8), and with each box held for ever. A finite run
  cannot show an infinite-horizon property; each run of 300 steps is checked for the Rabin
  pair on steps 150-300 (accepting colour seen, rejecting colour not seen) and for staying in
  the winning region (which, by the transfer argument on the Games page, is what guarantees
  the specification).

Run:  python reproductions/hscc2015_coogan_synthesis.py
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np

import ddma.benchmarks
from ddma.core import Box, read_hoa
from ddma.methods.mixed_monotone import build_mixed_monotone_abstraction, sign_stable_decomposition
from ddma.synthesis.omega import synthesize_omega

HOA_PATH = (
    Path(ddma.benchmarks.__file__).resolve().parent / "data" / "automata" / "coogan2015_traffic.hoa"
)
FORMULA = "GF ns1 & GF ns2 & FG q23 & G(h1 -> F l1) & G(h4 -> F l4)"
REPORTED = {"cells": 3600, "automaton_states": 46, "controller": True}

C_SAT = np.array([20, 20, 20, 20, 5, 5, 5, 5], float)
X_CRIT = np.array([50, 60, 60, 50, 40, 40, 40, 40], float)
W_SCALE = np.full(8, 0.75)
HEAD = np.array([0, 1, 0, 1, 0, 0, 1, 1])  # eta(l): signal 1 (left) = 0, signal 2 = 1
EW = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
TAIL = np.array([-1, 0, 1, -1, -1, -1, -1, -1])  # tau(l): -1 = entry link
BETA = np.zeros((8, 8))
ALPHA = np.zeros((8, 8))
for _l, _k, _b, _a in [(1, 2, 0.5, 1), (4, 3, 0.5, 1), (5, 2, 0.5, 0.5), (6, 2, 0.5, 0.5),
                       (7, 3, 0.5, 0.5), (8, 3, 0.5, 0.5)]:  # fmt: skip
    BETA[_l - 1, _k - 1], ALPHA[_l - 1, _k - 1] = _b, _a
MODES = np.array([[a, b] for a in (0, 1) for b in (0, 1)], float)  # m_v = 1: EW actuated
CELLS = [5, 6, 12, 10, 1, 1, 1, 1]
ENTRY = slice(4, 8)  # links 5-8, in z coordinates
BOXES = [((1, 3), 7.0), ((5, 6), 8.0), ((7, 8), 8.0)]


def traffic_F(x, m, w):
    """Eqs. (44)-(50) in the source's coordinates, rows x (k, 8), modes m (k, 2),
    disturbances w (k, 8). Accepts x = inf on links 5-8."""
    x = np.asarray(x, float)
    m = np.asarray(m, float)
    with np.errstate(over="ignore", invalid="ignore"):
        phi_out = C_SAT * (1 - np.exp(-x / C_SAT))
    phi_in = W_SCALE * (X_CRIT - x)
    s = np.where(EW, m[:, HEAD], 1 - m[:, HEAD])
    lim = phi_out.copy()
    for l_, k_ in zip(*np.nonzero(BETA)):
        lim[:, l_] = np.minimum(lim[:, l_], ALPHA[l_, k_] / BETA[l_, k_] * phi_in[:, k_])
    f_out = s * lim
    with np.errstate(invalid="ignore"):
        out = x - f_out + f_out @ BETA + w
    out[np.isinf(x)] = np.inf  # an infinite queue stays infinite (its own outflow is finite)
    return out


def to_z(x):
    """Coordinates of ddma: z_l = x_l on links 1-4, 1 - exp(-x_l / c_l) on links 5-8."""
    z = np.array(x, float, copy=True)
    z[..., ENTRY] = 1 - np.exp(-z[..., ENTRY] / C_SAT[ENTRY])
    return z


def from_z(z):
    """Inverse of :func:`to_z` (z = 1 gives x = inf)."""
    x = np.array(z, float, copy=True)
    with np.errstate(divide="ignore"):
        x[..., ENTRY] = -C_SAT[ENTRY] * np.log1p(-np.minimum(x[..., ENTRY], 1.0))
    return x


def traffic_G(z, m, w):
    """The model in ddma's coordinates."""
    return to_z(traffic_F(from_z(z), m, w))


def signs():
    """Sign pattern of Prop. 3 (unchanged by the increasing change of coordinates)."""
    S = np.ones((8, 8), int)
    for l_ in range(8):
        for k_ in range(8):
            if k_ != l_ and TAIL[k_] >= 0 and TAIL[k_] == TAIL[l_]:
                S[l_, k_] = -1
    return S


def disturbance():
    """The three disturbance boxes (eq. (32))."""
    out = []
    for links, ub in BOXES:
        hi = np.zeros(8)
        hi[[i - 1 for i in links]] = ub
        out.append((np.zeros(8), hi))
    return out


def domain() -> Box:
    """[0, x_crit] on links 1-4, [0, 1] (x in [0, inf]) on links 5-8, in z coordinates."""
    hi = X_CRIT.copy()
    hi[ENTRY] = 1.0
    return Box(np.zeros(8), hi)


def abstraction():
    """The mixed-monotone abstraction on 3,600 cells (pairs leaving the domain disabled)."""
    D = sign_stable_decomposition(traffic_G, signs(), np.eye(8), W=disturbance())
    return build_mixed_monotone_abstraction(D, domain(), MODES, CELLS)


def propositions():
    """The state propositions as closed boxes (see the module docstring)."""
    X = domain()

    def box(link_bounds):
        lo, hi = X.lo.copy(), X.hi.copy()
        for link, (a, b) in link_bounds.items():
            lo[link - 1], hi[link - 1] = a, b
        return Box(lo, hi)

    return {
        "q23": box({2: (0, 40), 3: (0, 40)}),
        "h1": box({1: (40, 50)}),
        "l1": box({1: (0, 30)}),
        "h4": box({4: (40, 50)}),
        "l4": box({4: (0, 30)}),
    }


def input_labels():
    """ns1 (ns2): the left (right) signal actuates its cross streets (m_v = 0)."""
    return {"ns1": MODES[:, 0] == 0, "ns2": MODES[:, 1] == 0}


AP = ("ns1", "ns2", "q23", "h1", "l1", "h4", "l4")


def automaton_step(state, val):
    """The hand-built automaton: state = (p1, p4, k) as 4 * k + 2 * p4 + p1; returns
    (next state, colours) for the letter ``val`` (set of true propositions)."""
    p1, p4, k = state & 1, state >> 1 & 1, state >> 2
    p1n = int((p1 or "h1" in val) and "l1" not in val)
    p4n = int((p4 or "h4" in val) and "l4" not in val)
    target = ("ns1" in val, "ns2" in val, not p1n, not p4n)[k]
    acc = set()
    if target:
        if k == 3:
            acc.add(1)
        k = (k + 1) % 4
    if "q23" not in val:
        acc.add(0)
    return 4 * k + 2 * p4n + p1n, frozenset(acc)


def _minimize(minterms, n):
    """Prime implicants (Quine-McCluskey) and a greedy cover of the minterms (tuples of
    0/1); returns cubes as tuples over {0, 1, None} (None: the variable does not occur)."""
    cubes = {tuple(m) for m in minterms}
    primes = set()
    while cubes:
        merged, used = set(), set()
        cl = sorted(cubes, key=lambda c: tuple(-1 if v is None else v for v in c))
        for a, b in itertools.combinations(cl, 2):
            diff = [i for i in range(n) if a[i] != b[i]]
            if len(diff) == 1 and a[diff[0]] is not None and b[diff[0]] is not None:
                c = list(a)
                c[diff[0]] = None
                merged.add(tuple(c))
                used |= {a, b}
        primes |= cubes - used
        cubes = merged
    todo = {tuple(m) for m in minterms}
    cover = []

    def covers(c, m):
        return all(v is None or v == x for v, x in zip(c, m))

    while todo:
        best = max(sorted(primes, key=str), key=lambda c: sum(covers(c, m) for m in todo))
        cover.append(best)
        todo = {m for m in todo if not covers(best, m)}
    return sorted(cover, key=str)


def traffic_automaton_hoa() -> str:
    """HOA text of the automaton (one edge per (state, successor, colours), guard = a
    minimised disjunction of conjunctions of literals over the propositions' indices)."""
    lines = [
        "HOA: v1",
        'name: "Coogan-Arcak 2015 Sec. 5.2 traffic specification"',
        "States: 16",
        "Start: 0",
        "acc-name: Rabin 1",
        "Acceptance: 2 Fin(0) & Inf(1)",
        "AP: 7 " + " ".join(f'"{a}"' for a in AP),
        "properties: trans-labels explicit-labels trans-acc deterministic complete",
        f'ddma-formula: "{FORMULA}"',
        "--BODY--",
    ]
    for s in range(16):
        lines.append(f"State: {s}")
        groups: dict = {}
        for bits in itertools.product((0, 1), repeat=len(AP)):
            val = {a for a, b in zip(AP, bits) if b}
            groups.setdefault(automaton_step(s, val), []).append(bits)
        for (d, acc), terms in sorted(groups.items(), key=lambda t: (t[0][0], sorted(t[0][1]))):
            cubes = _minimize(terms, len(AP))
            text = " | ".join(
                " & ".join(f"{i}" if v else f"!{i}" for i, v in enumerate(c) if v is not None)
                or "t"
                for c in cubes
            )
            a = " {" + " ".join(str(i) for i in sorted(acc)) + "}" if acc else ""
            lines.append(f"  [{text}] {d}{a}")
    lines.append("--END--")
    return "\n".join(lines) + "\n"


def traffic_automaton():
    """The stored automaton (``src/ddma/benchmarks/data/automata/coogan2015_traffic.hoa``)."""
    return read_hoa(HOA_PATH)


def synthesize():
    """(abstraction, controller, seconds for the abstraction, seconds for the game)."""
    t0 = time.perf_counter()
    abst = abstraction()
    t1 = time.perf_counter()
    ctrl = synthesize_omega(abst, traffic_automaton(), propositions(), input_labels())
    t2 = time.perf_counter()
    return abst, ctrl, t1 - t0, t2 - t1


def closed_loop(abst, ctrl, x0, boxes, steps=200):
    """Concrete closed loop from ``x0`` (source coordinates) with the disturbance box
    sequence ``boxes`` (indices into the source's three boxes, cycled), each at its upper
    corner (the maximal arrivals). Returns (states (steps+1, 8), modes (steps, 2), colours
    per step)."""
    x = np.asarray(x0, float)
    s = ctrl.initial_state
    xs, ms, cols = [x], [], []
    W = disturbance()
    for t in range(steps):
        z = to_z(x)
        q = int(abst.X.index_of(z[None])[0])
        p = int(ctrl.input[q, s])
        if p < 0:
            raise RuntimeError(f"left the winning set at step {t}")
        val = ctrl.valuation(z, p)
        es = ctrl.automaton.step(s, val)
        cols.append(es[0].acc)
        s = int(es[0].dst[0])
        w = W[boxes[t % len(boxes)]][1]
        # the model maps [0, inf) into itself (phi_out(x) <= x, inflows >= 0); clip the
        # rounding error of order 1e-15 below 0
        x = np.maximum(traffic_F(x[None], MODES[p][None], w[None])[0], 0.0)
        xs.append(x)
        ms.append(MODES[p])
    return np.array(xs), np.array(ms), cols


def accepted_tail(cols) -> bool:
    """Rabin pair on the second half of a finite run: colour 1 seen, colour 0 not seen
    (a sanity check of the closed loop, not a proof of the infinite-horizon property)."""
    tail = cols[len(cols) // 2 :]
    return any(1 in c for c in tail) and not any(0 in c for c in tail)


GRIDS_3600 = [  # cells on links 1-4 (each with faces at the thresholds 30, 40); 3,600 cells
    [5, 6, 12, 10], [10, 6, 6, 10], [5, 12, 12, 5], [10, 12, 6, 5], [5, 12, 6, 10],
    [10, 6, 12, 5], [10, 12, 3, 10], [10, 3, 12, 10],
]  # fmt: skip
FINE_GRID = [10, 12, 12, 10]  # width 5 on links 1-4: 14,400 cells
FIG6_X0 = np.array([45.0, 45.0, 45.0, 45.0, 0.0, 0.0, 0.0, 0.0])
RUNS = {  # disturbance box sequences (cycled), each box at its upper corner
    "boxes 1, 2, 3 in turn": [0, 1, 2],
    "box 1 (7 on links 1, 3) always": [0],
    "box 2 (8 on links 5, 6) always": [1],
    "box 3 (8 on links 7, 8) always": [2],
}


def winning_share(cells_1to4):
    """Winning cells of the synthesis on the grid ``cells_1to4`` (links 1-4) x 1 x 1 x 1 x 1."""
    global CELLS
    old = CELLS
    CELLS = list(cells_1to4) + [1, 1, 1, 1]
    try:
        abst = abstraction()
        ctrl = synthesize_omega(abst, traffic_automaton(), propositions(), input_labels())
        return abst.n_states, int(ctrl.winning_cells().sum())
    finally:
        CELLS = old


def random_runs(abst, ctrl, n_runs=100, steps=300, seed=0):
    """Closed loops from random winning states with random arrivals (a random box per step,
    a uniform point in it). Returns (runs accepted, runs, largest queue on links 1-4)."""
    rng = np.random.default_rng(seed)
    win = np.flatnonzero(ctrl.winning_cells())
    W = disturbance()
    ok, top = 0, np.zeros(4)
    for _ in range(n_runs):
        lo, hi = abst.X.cell_boxes(rng.choice(win, 1))
        z0 = lo[0] + rng.uniform(0, 1, 8) * (hi[0] - lo[0])
        x = from_z(z0)
        s = ctrl.initial_state
        cols = []
        for _t in range(steps):
            z = to_z(x)
            q = int(abst.X.index_of(z[None])[0])
            p = int(ctrl.input[q, s])
            if p < 0:
                raise RuntimeError("left the winning set")
            e = ctrl.automaton.step(s, ctrl.valuation(z, p))[0]
            cols.append(e.acc)
            s = int(e.dst[0])
            b = W[rng.integers(3)]
            w = b[0] + rng.uniform(0, 1, 8) * (b[1] - b[0])
            x = np.maximum(traffic_F(x[None], MODES[p][None], w[None])[0], 0.0)
            top = np.maximum(top, x[:4])
        ok += accepted_tail(cols)
    return ok, n_runs, top


def figure6(abst, ctrl, path):
    """Fig. 6 analogue: links 1-4 and the two signals over 35 periods from FIG6_X0 with the
    boxes in turn at their upper corners."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs, ms, _ = closed_loop(abst, ctrl, FIG6_X0, RUNS["boxes 1, 2, 3 in turn"], 35)
    fig, (a, b) = plt.subplots(2, 1, figsize=(6, 4.5), sharex=True, height_ratios=[3, 1])
    for i in range(4):
        a.plot(xs[:, i], label=f"Link {i + 1}")
    a.axhline(40, color="0.6", lw=0.8, ls="--")
    a.axhline(30, color="0.6", lw=0.8, ls=":")
    a.set_ylabel("vehicles on link")
    a.legend(ncol=2, fontsize=8)
    for v in range(2):
        for t, m in enumerate(ms[:, v]):
            b.add_patch(plt.Rectangle((t, v + 0.6), 1, 0.8, color="tab:green" if m else "tab:red"))
    b.set_ylim(0.4, 2.6)
    b.set_yticks([1, 2])
    b.set_ylabel("signal")
    b.set_xlabel("time period (15 s)")
    b.set_xlim(0, 35)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None):
    """Print the recomputed numbers next to the source's."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--grids", action="store_true", help="all 3,600-cell grids and the 14,400-cell grid"
    )
    ap.add_argument("--figure", default=None, help="write the Fig. 6 analogue to this file")
    args = ap.parse_args(argv)
    abst, ctrl, t_abs, t_game = synthesize()
    win = ctrl.winning_cells()
    print("Coogan and Arcak 2015, Sec. 5.2: synthesis from the traffic specification")
    print(f"  formula: {FORMULA}")
    print(f"  grid on links 1-4: {CELLS[:4]}, one cell for links 5-8 (x in [0, inf])")
    print(
        f"  cells {abst.n_states:,} (reported {REPORTED['cells']:,}); "
        f"enabled pairs {int(abst.enabled.sum()):,} of {abst.enabled.size:,}"
    )
    print(
        f"  automaton: {ctrl.automaton.n_states} states, {ctrl.automaton.acceptance} "
        "(reported: 46-state Rabin automaton)"
    )
    print(
        f"  controller exists (reported: yes): {'yes' if win.any() else 'no'}; "
        f"winning cells {int(win.sum()):,} of {abst.n_states:,} ({win.mean():.1%})"
    )
    lo, hi = abst.X.cell_boxes(np.flatnonzero(~win))
    if lo.size:
        print(
            f"  losing cells: x1 in [{lo[:, 0].min():g}, {hi[:, 0].max():g}] "
            f"and x2 in [{lo[:, 1].min():g}, {hi[:, 1].max():g}]"
        )
    print(f"  time: abstraction {t_abs:.1f} s, game {t_game:.1f} s")
    print("  closed loops of the concrete model, 300 steps from x0 = (45, 45, 45, 45, 0, 0, 0, 0):")
    for name, boxes in RUNS.items():
        xs, ms, cols = closed_loop(abst, ctrl, FIG6_X0, boxes, 300)
        print(
            f"    {name:32s} Rabin pair on steps 150-300: {accepted_tail(cols)}; "
            f"max links 1-4 {np.round(xs[:, :4].max(0), 1).tolist()}; "
            f"last {np.round(xs[-1, :4], 1).tolist()}"
        )
    ok, n, top = random_runs(abst, ctrl)
    print(
        f"    random states and arrivals: Rabin pair on steps 150-300 in {ok} of {n} runs; "
        f"max links 1-4 {np.round(top, 1).tolist()}"
    )
    if args.grids:
        print("  grid sensitivity (cells on links 1-4 -> winning cells):")
        for g in GRIDS_3600 + [FINE_GRID]:
            n_c, n_w = winning_share(g)
            print(f"    {str(g):18s} {n_c:6,} cells  winning {n_w:6,} ({n_w / n_c:.1%})")
    if args.figure:
        figure6(abst, ctrl, args.figure)
        print(f"  figure written: {args.figure}")


if __name__ == "__main__":
    main()
