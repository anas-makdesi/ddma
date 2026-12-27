"""Saoud, Jagtap, Zamani and Girard, "Compositional abstraction-based synthesis for
interconnected systems: An approximate composition approach", IEEE Trans. Control of Network
Systems, 2021 (read as arXiv:2002.02014v2), recomputed with
``ddma.methods.approximate_composition``.

1. Example 5.4 (Figs. 3 and 4): safety for two finite components, for the network at once and
   bottom-up.
2. Thm. 4.1 as printed fails: two components whose relations hold and whose networks are not
   related. The corrected local condition finds the fault.
3. Thm. 5.6 fails for a positive tolerance when one nearby internal input is enough, and holds
   when all are asked for.
4. The traffic network of Sec. 6.2 with different abstractions: input sequences for section 1,
   cells for sections 2 to 4, on a coarser grid than the source's.

Not recomputed (see docs/REPRODUCTION.md): the DC microgrid of Sec. 6.1 (its bus conductances,
demands and input sets are not printed), the traffic network at the printed precision, run
times.

Run: ``python reproductions/tcns2021_saoud.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.benchmarks import traffic_ring as tr
from ddma.core import Box, LinearSystem, split_system
from ddma.methods.approximate_composition import (
    Composition,
    TableComponent,
    cell_component,
    local_counterexample,
    network_counterexample,
    sequence_component,
)


def table(k, n_w, moves):
    """One external input; ``moves[x, w]`` lists the successors."""
    T = np.zeros((k, 1, n_w, k), bool)
    for (x, w), after in moves.items():
        T[x, 0, w, after] = True
    return T


def example_5_4():
    # a, b = 0, 1 and alpha, beta, gamma = 0, 1, 2, read from Fig. 3
    S1 = TableComponent(
        [0, 1],
        table(2, 3, {(0, 0): [1], (0, 1): [0], (0, 2): [1], (1, 0): [0], (1, 1): [1], (1, 2): [1]}),
        (1,),
        [0, 1, 2],
    )
    S2 = TableComponent(
        [0, 1, 2],
        table(3, 2, {(0, 0): [0], (0, 1): [0], (1, 0): [0], (1, 1): [1], (2, 0): [1], (2, 1): [0]}),
        (0,),
        [0, 1],
    )
    return Composition((S1, S2)), [np.array([1, 1], bool), np.array([0, 1, 0], bool)]


def item_1():
    net, safe = example_5_4()
    T = net.transitions()
    print(f"1. network: {T.n_states} states, {T.n_transitions()} transitions")
    once, up = net.safety(safe, bottom_up=False), net.safety(safe)
    names = [s + t for s in "ab" for t in ("alpha", "beta", "gamma")]
    for name, g in (("at once  ", once), ("bottom-up", up)):
        W, _ = g.full()
        print(f"   {name}: safe states {[names[i] for i in np.flatnonzero(W)]}")
    C = [c.restrict(c.largest_controller(s)) for c, s in zip(net.components, safe)]
    kept = [c.table.any(axis=(1, 2, 3)) for c in C]
    R = Composition(tuple(C)).transitions(kept)
    print(f"   controlled components: {R.n_states} states, {R.n_transitions()} transition")


def item_2():
    follow = np.zeros((2, 1, 2, 2), bool)
    follow[:, 0, 0, 0] = follow[:, 0, 1, 1] = True  # x+ = w
    zero = np.zeros((2, 1, 2, 2), bool)
    zero[:, 0, :, 0] = True  # x+ = 0
    one = TableComponent([1.0], np.ones((1, 1, 1, 1), bool))
    S, S_hat = (TableComponent([0.0, 1.0], T, (1,), [0.0, 1.0]) for T in (follow, zero))
    eye, mu = np.eye(2, dtype=bool), 1.0
    print("2. S_1: x+ = w, its abstraction: x+ = 0; S_2 stays at 1; eps = 0, mu = 1")
    for rule, name in (("some", "Def. 2.3 as printed"), ("all", "corrected order   ")):
        print(f"   {name}: counterexample {local_counterexample(S, S_hat, eye, mu=mu, rule=rule)}")
    found = network_counterexample(
        Composition((S, one)), Composition((S_hat, one), [mu, 0.0]), [eye, np.ones((1, 1), bool)]
    )
    print(f"   networks: counterexample {found}")


def item_3():
    T = np.zeros((2, 1, 2, 2), bool)
    T[0, 0, 0, 0] = T[0, 0, 1, 1] = T[1, 0, :, 1] = True  # state 1 is bad, w = 1 leads there
    S1 = TableComponent([0.0, 1.0], T, (1,), [0.0, 1.0])
    S2 = TableComponent([0.0], np.ones((1, 1, 1, 1), bool))
    safe = [np.array([True, False]), np.array([True])]
    print("3. S_1 stays good after w = 0 and turns bad after w = 1; S_2 stays at 0; M = (1, 0)")
    for rule in ("some", "all"):
        full = Composition((S1, S2), [1.0, 0.0], rule).safety(safe, bottom_up=False)
        C = [c.restrict(c.largest_controller(s)) for c, s in zip((S1, S2), safe)]
        up = Composition(tuple(C), [1.0, 0.0], rule).safety(safe, bottom_up=False)
        print(
            f"   rule {rule!r:6s}: safe states of the network at once {int(full.winning.sum())}, "
            f"from controlled components {int(up.winning.sum())}"
        )


def traffic(cells, length, start, sequences=True):
    A, B = tr.matrices()
    J = np.hstack([A, B])

    def f(x, u):
        return x @ A.T + u @ B.T

    lights, none = np.array([[0.0], [1.0]]), np.zeros((1, 0))
    lo, hi = (2.0, 5.0, 5.0, 5.0), 25.0
    system = LinearSystem(A, B, state_space=Box(lo, [hi] * 4), input_space=Box([0] * 3, [1] * 3))
    network = split_system(system)  # one part per section
    inputs = (lights, none, lights, lights)
    comps = [cell_component(network, J, J, i, lo[i], hi, cells, U) for i, U in enumerate(inputs)]
    if sequences:
        comps[0] = sequence_component(A[0, 0], B[0, 0] * lights[:, 0], length, start, inputs=lights)
    net = Composition(tuple(comps), u_index=network.input_index)
    safe = [np.ones(c.n_states, bool) for c in comps]
    if sequences:
        y, e = comps[0].outputs[:, 0], comps[0].error
        safe[0] = (y >= lo[0] + e) & (y <= hi - e)
    return f, net, safe


def run(f, game, x, steps=50):
    top, low = np.full(4, -np.inf), np.full(4, np.inf)
    for _ in range(steps):
        x = f(x[None], game.safe_input(x)[None])[0]
        top, low = np.maximum(top, x), np.minimum(low, x)
    assert np.all(low >= [2, 5, 5, 5]) and np.all(top <= 25)
    return low, top


def item_4():
    A, _ = tr.matrices()
    print("4. traffic, sections 2 to 4 in 20 cells of width 1 (source: precision 0.1)")
    c = sequence_component(A[0, 0], [0.0, 5.0], 8, 10.0)
    print(
        f"   section 1 by sequences of 8 lights from 10: precision {c.error:.4f} (source: 0.0016), "
        f"outputs up to {c.outputs.max():.3f}"
    )
    for sequences in (True, False):
        f, net, safe = traffic(20, 5, 10.0, sequences)
        up, once = net.safety(safe), net.safety(safe, bottom_up=False)
        same = all(np.array_equal(a, b) for a, b in zip(up.full(), once.full()))
        kind = "5 lights" if sequences else "20 cells"
        print(
            f"   section 1 by {kind}: {up.winning.sum()} of {np.prod(net.shape)} states win; "
            f"bottom-up plays on {up.n_played}, at once on {once.n_played}, same result: {same}"
        )
        x = np.array(tr.X_START)
        if up.contains(x)[0]:
            low, top = run(f, up, x)
            print(f"   from {tr.X_START}: 50 steps in {np.round(low, 2)} to {np.round(top, 2)}")
        else:
            print(f"   the start {tr.X_START} of Fig. 8 is not related to any safe state")
            x = np.array([9.0, 15.0, 20.0, 16.0])
            if up.contains(x)[0]:
                low, top = run(f, up, x)
                print(f"   from {x}: 50 steps in {np.round(low, 2)} to {np.round(top, 2)}")


if __name__ == "__main__":
    item_1()
    item_2()
    item_3()
    item_4()
