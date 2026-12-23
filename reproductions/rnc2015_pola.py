"""Pola, Pepe and Di Benedetto, "Symbolic models for time-varying time-delay systems via
alternating approximate bisimulation", Int. J. Robust Nonlinear Control 25(14), 2328-2347, 2015
(read as arXiv:1011.5835v2), Sec. 7, recomputed with ``ddma.methods.time_delay``.

The method in ddma is that of Pola, Pepe, Di Benedetto and Tabuada 2010 (Syst. Control Lett.;
read as arXiv:0903.0361v3), which has no example. The follow-up paper by the same group has one:

    x1' = -8 x1 + tanh(x2(t - D(t))),
    x2' = -9 x2 + sin(x1(t - D(t))) + cos(x2) u(t - 10),    D(t) in [0.001, 0.01],

from rest: stay in the positive orthant, reach X1 = [0.01, inf) x [0.1, inf) within 4 s, stay
there for at least 4 s, reach X2 and stay there for at least 12 s.

1. The printed constants: bound on the second derivative, assumption (A.7.3), condition (5.4)
   with the printed lattice (0.04) and with 0.004.
2. The printed control strategy, simulated with the printed delay signal, against the printed
   states. They agree if a lattice step is 0.004 and the input is 1 + 0.0005 k. Fig. 1 against
   the same run: it shows another strategy.
3. Whether the simulated run meets the specification.
4. ddma's stability bounds and models of the same system, delay known and unknown.
5. The specification certified with a known delay of 0.01, then simulated. An input is the one
   that arrives in the period, to be issued 10 s before (run ahead on the symbolic model).
6. The counterexample of R-0151, item 6, to Theorem 5.2 of the 2010 paper.

Run: ``python reproductions/rnc2015_pola.py``.
"""

from __future__ import annotations

import numpy as np

from ddma import reach_avoid
from ddma.core import Box, label_balls, tracking_controller
from ddma.methods.time_delay import (
    DelaySystem,
    build_delay_symbolic_model,
    cover_inputs,
    halanay_certificate,
    spline_error,
)

TAU, EPS = 2.0, 0.12
STATES = [(4, 30), (3, 22), (4, 31), (3, 20), (3, 24), (2, 20), (3, 21), (4, 33), (4, 31), (3, 25)]
STATES = np.array(STATES + [(4, 35), (3, 19), (3, 27), (3, 26)])
LABELS = [186, -396, 248, -562, -268, -546, -484, 388, 234, -220, 542, -560, -74, -142]


# plateaus of x2 (x1) in Fig. 1, one per period, read off the figure's pixels (step 0.001)
FIG_X2 = [0.0986, 0.1028, 0.1196, 0.1070, 0.1406, 0.1007, 0.1290]
FIG_X2 += [0.0923, 0.0997, 0.0965, 0.1259, 0.090, 0.1143, 0.0923]
FIG_X1 = [0.0123, 0.0129, 0.0150, 0.0133, 0.0175, 0.0126, 0.0161]
FIG_X1 += [0.0116, 0.0124, 0.0120, 0.0157, 0.0112, 0.0143, 0.0115]


def rhs(x, xd, u):
    return np.stack(
        [
            -8 * x[:, 0] + np.tanh(xd[:, 0, 1]),
            -9 * x[:, 1] + np.sin(xd[:, 0, 0]) + np.cos(x[:, 1]) * u[:, 0],
        ],
        1,
    )


def delay_signal(t):
    return [0.0055 + 0.0045 * np.sin(0.01 * t)]


def system(unknown, U=(0.7, 1.3), region=0.5):
    s = DelaySystem(
        rhs,
        2,
        Box([U[0]], [U[1]]),
        delays=None if unknown else [0.01],
        delay_ranges=[[1e-3, 1e-2]] if unknown else None,
        input_delay=10.0,
    )
    k, c = max(np.abs(U)) * np.sin(region), np.cos(region)
    cert = halanay_certificate(
        s,
        ([[-8, 0], [0, -9 - k]], [[-8, 0], [0, -9 + k]]),
        ([[[0, 0], [c, 0]]], [[[0, 1], [1, 0]]]),
        ([[0], [c]], [[0], [1]]),
        region=region,
    )
    return s, cert


def beta(r):
    return 4.3580 * np.exp(-1.0870 * TAU) * r


def item_1():
    bx = 2.8920 * 0.5  # beta_ISS(0.5, 0)
    M = (2 * bx + 0.3) * (1 + 0.2) * 9.3 * 27.9
    print(f"1. bound on the second derivative {M:.2f} (printed 993.8845)")
    a = 2.8920 * np.exp(-1.0870 * TAU) * 0.5 + 0.9592 * 0.3
    print(f"   (A.7.3): {a:.4f} <= 0.5")
    lam_d = spline_error(TAU / 2, 1, 6e-6, 0.001, "source")
    print(f"   delay lattice: {lam_d:.3e} (printed 1.4e-4)")
    for theta in (0.04, 0.004):
        lam_x = spline_error(0.01, 0, theta, M, "source")
        d = 194.1666 * lam_d
        total = max(beta(EPS), 13.5647 * 5e-4 + d) + max(beta(lam_x), d) + lam_x
        print(
            f"   state lattice {theta}: spline error {lam_x:.4f} (printed 0.02), left side of "
            f"(5.4) {total:.3f}, {'meets' if total <= EPS else 'violates'} <= {EPS}"
        )


def run(step_input, centre):
    """States after each period under the printed strategy."""
    s, _ = system(True, (-1.0, 3.0))
    x, out = np.zeros((1, 2, 2)), []
    for i, k in enumerate(LABELS):
        x = s.flow(x, [centre + step_input * k], TAU, delays=delay_signal, t0=10 + i * TAU, dt=1e-3)
        out.append(x[0, -1])
    return np.array(out)


def item_2():
    for step, inp, centre in ((0.04, 5e-4, 0.0), (0.004, 5e-4, 0.0), (0.004, 5e-4, 1.0)):
        e = np.abs(run(inp, centre) / step - STATES).max(axis=1)
        print(
            f"2. lattice step {step}, input {centre:g} + {inp:g} k: largest difference to the "
            f"printed states {e.max():.2f} steps, {np.sum(e <= 0.6)} of 14 within 0.6"
        )


def dense_run():
    """The run of the printed strategy, one value every 0.02 s."""
    s, _ = system(True, (-1.0, 3.0))
    x, H, n = np.zeros((1, 5, 2)), [np.zeros((1, 2))], int(round(TAU / 0.02))
    for i in range(n * len(LABELS)):
        u = [1.0 + 5e-4 * LABELS[i // n]]
        x = s.flow(x, u, 0.02, delays=delay_signal, t0=10 + 0.02 * i, dt=1e-3)
        H.append(x[0, -1:])
    return 0.02 * np.arange(len(H)), np.concatenate(H)


def longest(ok, t):
    """Start and length of the longest stretch of time with ``ok``."""
    best, start = (np.nan, 0.0), None
    for i, v in enumerate(ok):
        if v:
            start = t[i] if start is None else start
            if t[i] - start > best[1]:
                best = (start, t[i] - start)
        else:
            start = None
    return best


def item_2_figure():
    x, f1, f2 = run(5e-4, 1.0), np.array(FIG_X1), np.array(FIG_X2)
    print(
        f"   Fig. 1 shows another run: x2 at the end of a period differs by up to "
        f"{np.abs(x[:, 1] - f2).max():.3f} from the printed strategy's; the figure fits the "
        f"system (x1 = tanh(x2) / 8 within {np.abs(np.tanh(f2) / 8 - f1).max():.4f})"
    )


def item_3():
    t, x = dense_run()
    in1 = (x[:, 0] >= 0.01) & (x[:, 1] >= 0.1)
    a, b = longest(in1, t)
    first = t[np.argmax(in1)]
    print(
        f"3. simulated run: smallest coordinate {x.min():.4f}, X1 first reached {first:.2f} s "
        f"after the input arrives, longest stay in X1 {b:.2f} s (from {a:.2f} s)"
    )
    for name, lo in (
        ("[0.08, 0.15] x [0.08, 0.15]", 0.08),
        ("[0.008, 0.015] x [0.08, 0.15]", 0.008),
    ):
        hi = 0.15 if lo == 0.08 else 0.015
        ok = (x[:, 0] >= lo) & (x[:, 0] <= hi) & (x[:, 1] >= 0.08) & (x[:, 1] <= 0.15)
        a, b = longest(ok, t)
        print(f"   longest stay in X2 = {name}: {b:.2f} s" + (f" (from {a:.2f} s)" if b else ""))
    last = t >= 2 * TAU * 4
    print(
        f"   from 16 s on: x1 in [{x[last, 0].min():.4f}, {x[last, 0].max():.4f}], "
        f"x2 in [{x[last, 1].min():.4f}, {x[last, 1].max():.4f}]"
    )


def item_4():
    for unknown in (False, True):
        s, c = system(unknown)
        inp, om = cover_inputs(s.input_set, 2.5e-4)
        if not unknown:
            print(
                f"4. ddma's stability bounds: beta(1, 2) = {c.beta(1, 2.0):.2e} (authors "
                f"{beta(1):.3f}), gamma(1) = {c.gamma(1):.4f} (authors 13.5647), rate {c.rate:.3f}"
            )
        for theta in (0.004, 0.0005):
            m = build_delay_symbolic_model(s, c, TAU, inp, N=0, theta=theta, omega=om)
            print(
                f"   delay {'in [0.001, 0.01]' if unknown else '0.01'}, theta {theta}: "
                f"{m.n_states} states, {m.n_inputs} inputs, precision {m.eps:.5f} (authors 0.12)"
            )


def item_5():
    goal, orthant = Box([0.01, 0.1], [0.015, 0.15]), Box([-0.002, -0.002], [0.5, 0.5])
    for unknown in (False, True):
        s, c = system(unknown)
        inp, _ = cover_inputs(s.input_set, 0.01)
        m = build_delay_symbolic_model(s, c, TAU, inp, N=1, theta=0.0005)
        sets = {"goal": m.history_box(goal), "near": m.history_box(orthant)}
        lab = label_balls(m.relation().witness, sets)
        keep = m.finite_transitions().safety(lab.mask("goal")).winning
        print(
            f"5. delay {'unknown' if unknown else 'known  '}: precision {m.eps:.5f}, "
            f"{int(lab.mask('goal').sum())} of {m.n_states} states surely in X1 and X2, "
            f"{int(keep.sum())} of them can stay for ever"
        )
        if not keep.any():
            continue
        ctrl = reach_avoid(m, keep, ~lab.mask("near"))
        tr = tracking_controller(m, ctrl)
        x0 = m.history(lambda r: np.zeros(2))
        xs, _, _ = tr.closed_loop(x0, lambda x, u, rng, m=m: m.step(x, u)[0], 5)
        print(
            f"   from rest the goal is certified after {ctrl.value[0]:.0f} period(s); simulated "
            f"x(2) = ({xs[1][-2]:.4f}, {xs[1][-1]:.4f})"
        )


def item_6():
    D, tau, lam = 0.1, 1.0, 0.1
    s = DelaySystem(lambda x, xd, u: -x + u, 1, Box([0], [1]), [D])
    r = np.linspace(-D, 0, 101)
    q = -lam * np.cos(np.pi * r / D)
    z = s.flow(q[None, :, None], [0.0], tau)[0, :, 0]
    print(
        f"6. x' = -x + u: successor of the oscillating state lies in [{z.min():.4f}, "
        f"{z.max():.4f}]; its distance to that state is {np.abs(q - z).max():.4f}, to every "
        f"other state more than {lam - z.max():.4f} (allowed {lam})"
    )


if __name__ == "__main__":
    item_1()
    item_2()
    item_2_figure()
    item_3()
    item_4()
    item_5()
    item_6()
