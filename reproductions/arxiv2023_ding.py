"""Ding, Hashimoto and Takai, arXiv 2310.09480 (2023): Synthesis of event-triggered controllers
for SIRS epidemic models (theory register R-0276; ddma.methods.event_lines).

An epidemic: S and I are the fractions of susceptible and infected people, the input u is the
infection rate under three levels of public measures. The measure may change only when I has
changed by a threshold of 0.01, 0.02 or 0.03, which the controller picks together with u. Goal:
from the safe set XS = {S >= 0.45, I <= 0.10} reach XF = {S >= 0.60, I <= 0.05}, stay in XS on
the way and in XF from then on (source, Sec. 4, Table 1; grid steps 0.01).

Reproduced:
- Algorithms 1 and 2 with the source's decomposition function (9), (10) and its choice of safe
  and target states: every line state is won, and the five starts of Figs. 4 and 5 are won;
- the run of Figs. 6 and 7 from (0.80, 0.085): with the choices read off Fig. 7 (upper), the
  simulated times of the events agree with the figure;
- closed loops from the five starts with the choice rule (37) to (40): all reach XF and stay.

What the source does not print: the set X0 of initial states, how (37) is minimised over an
infinite horizon (here: dynamic programming on the line states, then the best first choice from
the exact state), and any number for the cost. It prints no table of results, so the comparison
is with its figures.

Findings:
- With the printed state sets the run of Figs. 6 and 7 is not allowed: X~F is the interior
  of XF, so I = 0.05 is no target state, but the run is read there again and again. With all
  cells inside XF as target states, and the sharper decomposition function, every choice of the
  run leads to won states only.
- The "previous optimal control" of Fig. 7 (lower) does not minimise (42) as printed: (42) asks
  for x(T) in XF only at T = 200, so u = 0.26 can be held until about day 170; the figure's
  input settles near 0.24 from about day 107 on. (The first weeks agree with the figure.)

Run:  python reproductions/arxiv2023_ding.py
"""

import numpy as np

from ddma.benchmarks import sirs_epidemic as sirs
from ddma.core import Box
from ddma.methods.event_lines import build_line_abstraction, line_system, reach_and_stay

ETA = 0.01
LINES = (1, 2, 3)  # thresholds 0.01, 0.02, 0.03
HORIZON = 300.0
LAMBDA = 0.99
START = (0.80, 0.085)
#: (u, threshold in lines) read off Fig. 7 (upper) and the crosses of Fig. 6 (a)
FIG7 = [(0.22, 2), (0.17, 3), (0.26, 1), (0.26, 1), (0.22, 1), (0.26, 1), (0.22, 1), (0.26, 1),
        (0.22, 1), (0.26, 1), (0.22, 1)]  # fmt: skip
#: times of the events, read off Fig. 7 (upper) to about 1 day
FIG7_TIMES = (37, 50, 72, 89, 106, 124, 140, 159, 175, 194)


def model(d):
    """The finite model for the decomposition function ``d``."""
    return build_line_abstraction(
        d, Box([0.0, 0.0], [1.0, 0.12]), [ETA, ETA], 1, [[u] for u in sirs.RATES], LINES,
        region=Box([0.0, 0.0], [1.5, 2.0]), exists=sirs.exists, horizon=HORIZON,
    )  # fmt: skip


def interior(A, S_min, I_max):
    """The source's choice of states: grid points whose neighbours at distance eta also lie in
    {S >= S_min, 0 <= I <= I_max, S + I <= 1} (Int, end of Sec. 1)."""
    p = np.rint(np.vstack([A.points, A.points]) / ETA)
    lo, hi = p - 1, p + 1
    return (
        (lo[:, 0] >= round(S_min / ETA)) & (lo[:, 1] >= 0) & (hi[:, 1] <= round(I_max / ETA))
        & (hi.sum(axis=1) <= round(1 / ETA))
    )  # fmt: skip


def closed_loop(plant, x, choose, days=200.0, n_max=100):
    """Readings (time, state, (u, k)) until ``days`` have passed."""
    x, t, out = np.asarray(x, float), 0.0, []
    while t < days and len(out) < n_max:
        c = choose(x, len(out))
        if c is None:
            break
        out.append((t, x, tuple(c)))
        y, dt = plant.dynamics.run(x[None], np.array([c], float))
        x = np.array([y[0, 0], np.rint(y[0, 1] / ETA) * ETA])
        t += float(dt[0])
    return out


def stage(u, t0, t1):
    """The integral of LAMBDA^t / u from t0 to t1 (source, (41))."""
    return (LAMBDA**t0 - LAMBDA**t1) / (-np.log(LAMBDA) * u)


def effort(run, days=200.0):
    """The cost (42) of a closed-loop run over the first ``days``."""
    ends = [r[0] for r in run[1:]] + [days]
    return sum(stage(r[2][0], r[0], min(e, days)) for r, e in zip(run, ends))


def cheapest(ctrl, plant):
    """The choice rule (37) to (40) with an infinite horizon: the values of the line states by
    dynamic programming (runs from the grid points, values between them interpolated in S), then
    the best first choice from the exact state."""
    A = ctrl.going
    N, (n_S, n_I) = A.n_points, A.shape
    win = ctrl.winning[:N]
    allowed = np.where(ctrl.stay[:, None], ctrl.stay_allowed, ctrl.allowed)[:N] & win[:, None]
    q, p = np.nonzero(allowed)
    y, dt = plant.dynamics.run(A.points[q], A.inputs[p])
    worst = 1 / (-np.log(LAMBDA) * min(sirs.RATES))  # u = 0.17 for ever

    def at(V, y):
        G, W = V.reshape(n_S, n_I), win.reshape(n_S, n_I)
        i = np.clip(np.floor(y[:, 0] / ETA).astype(int), 0, n_S - 2)
        j, f = np.rint(y[:, 1] / ETA).astype(int), y[:, 0] / ETA - i
        a, b, wa, wb = G[i, j], G[i + 1, j], W[i, j], W[i + 1, j]
        return np.where(wa & wb, (1 - f) * a + f * b, np.where(wa, a, b))

    V, cost = np.full(N, worst), stage(A.inputs[p, 0], 0.0, dt)
    for _ in range(2000):
        new = np.full(N, np.inf)
        np.minimum.at(new, q, cost + LAMBDA**dt * at(V, y))
        new[~win] = worst
        if np.max(np.abs(new - V)) < 1e-9:
            break
        V = new

    def choose(x, k):
        rows = ctrl.inputs(x, start=k == 0)
        if not len(rows):
            return None
        y, dt = plant.dynamics.run(np.repeat(x[None], len(rows), axis=0), rows)
        return rows[int(np.argmin(stage(rows[:, 0], 0.0, dt) + LAMBDA**dt * at(V, y)))]

    return choose


def stays_from(run, S):
    """The first reading from which on all readings lie in the box S (None: never)."""
    ok = [bool(np.all(r[1] >= S.lo - 1e-9) and np.all(r[1] <= S.hi + 1e-9)) for r in run]
    k = len(ok)
    while k and ok[k - 1]:
        k -= 1
    return k if k < len(ok) else None


def plain_optimum(days=200, piece=4.0, sub=8):
    """A feasible input for (42) as printed, by a search over inputs constant on pieces of
    ``piece`` days (SLSQP; a local optimum, so an upper bound on the minimum): its cost and its
    values."""
    from scipy.optimize import minimize

    n = int(days / piece)
    t = piece * np.arange(n + 1)
    w = (LAMBDA ** t[:-1] - LAMBDA ** t[1:]) / -np.log(LAMBDA)

    def states(V):  # rows of inputs -> (rows, n * sub, 2)
        x, h, out = np.tile(START, (len(V), 1)), piece / sub, []
        for k in range(n):
            u = V[:, [k]]
            for _ in range(sub):
                k1 = sirs.vector_field(x, u)
                k2 = sirs.vector_field(x + h / 2 * k1, u)
                k3 = sirs.vector_field(x + h / 2 * k2, u)
                x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + sirs.vector_field(x + h * k3, u))
                out.append(x)
        return np.stack(out, axis=1)

    def rest(V):
        Z = states(np.atleast_2d(V))
        end = np.stack([Z[:, -1, 0] - 0.60, 0.05 - Z[:, -1, 1]], axis=1)
        return 100 * np.hstack([0.10 - Z[:, ::2, 1], Z[:, ::2, 0] - 0.45, end])

    def slope(v):
        e = 1e-6
        return ((rest(v + e * np.eye(n)) - rest(v)) / e).T

    r = minimize(
        lambda v: np.sum(w / v), np.full(n, 0.22), jac=lambda v: -w / v**2, method="SLSQP",
        bounds=[(0.17, 0.26)] * n, options={"maxiter": 300, "ftol": 1e-8},
        constraints={"type": "ineq", "fun": lambda v: rest(v)[0], "jac": slope},
    )  # fmt: skip
    return float(r.fun), r.x, float(rest(r.x).min() / 100)


def main():
    print("Ding, Hashimoto, Takai 2023: event-triggered measures against an epidemic")
    plant = line_system(sirs.benchmark().system, 1, ETA, 0.05, HORIZON, resolution=6000)
    controllers = {}
    for name, d in (
        ("source's (9), (10)", sirs.decomposition),
        ("sharper", sirs.tight_decomposition),
    ):
        A = model(d)
        N = A.n_points
        for states in ("interior", "all cells inside"):
            kw = {}
            if states == "interior":
                kw = dict(
                    safe_states=interior(A, 0.45, 0.10), target_states=interior(A, 0.60, 0.05)
                )
            c = reach_and_stay(A, sirs.SAFE, sirs.TARGET, **kw)
            controllers[name, states] = c
            safe = kw.get("safe_states", A.states_inside(sirs.SAFE))
            goal = kw.get("target_states", A.states_inside(sirs.TARGET))
            starts = [A.state_of(x, start=True) for x in sirs.STARTS]
            print(
                f"  decomposition function: {name}; states: {states}\n"
                f"    target: stays in {c.stay[:N].sum()} of {goal[:N].sum()} line states; "
                f"reach: {c.winning[:N].sum()} of {safe[:N].sum()} line states won, "
                f"{sum(c.winning[starts])} of {len(starts)} starts of Figs. 4 and 5 won"
            )
    c = controllers["sharper", "all cells inside"]
    A = c.going
    run = closed_loop(plant, START, lambda x, k: FIG7[k] if k < len(FIG7) else None)
    gap = max(abs(r[0] - t) for r, t in zip(run[1:], FIG7_TIMES))
    print("  run of Figs. 6 and 7, choices read off Fig. 7:")
    print("    event times " + " ".join(f"{r[0]:.0f}" for r in run[1:]))
    print("    figure      " + " ".join(str(t) for t in FIG7_TIMES) + f"  (gap <= {gap:.1f})")
    for key, name in (
        (("source's (9), (10)", "interior"), "source's function, interior"),
        (("sharper", "all cells inside"), "sharper, all cells inside"),
    ):
        k = controllers[key]
        into_won = k.going.transitions.all_in(k.winning)
        n_ok = n_won = 0
        for i, (_, x, choice) in enumerate(run):
            n_ok += any(np.allclose(r, choice) for r in k.inputs(x, start=i == 0))
            p = int(np.argmin(np.abs(k.going.inputs - choice).sum(axis=1)))
            n_won += bool(into_won[k.going.state_of(x, start=i == 0), p])
        print(f"    {name}: {n_ok} of {len(run)} choices allowed, {n_won} lead to won states only")
    print(
        f"  closed loops with (37) to (40), 200 days (cost (42); Fig. 7's run: {effort(run):.0f})"
    )
    choose = cheapest(c, plant)
    for x in sirs.STARTS:
        r = closed_loop(plant, x, choose)
        k = stays_from(r, sirs.TARGET)
        q = A.state_of(x, start=True)
        print(
            f"    from ({x[0]:.2f}, {x[1]:.3f}): {len(r) - 1} changes, in XF for good from day "
            f"{r[k][0]:.0f} (reading {k}); cost {effort(r):.0f}; the fastest choice is proven "
            f"to need at most {c.time[q]:.0f} days"
        )
    cost, u, margin = plain_optimum()
    top = np.flatnonzero(u > 0.2599)
    top = top[: np.argmax(np.diff(top) > 1) + 1]  # the first unbroken stretch at 0.26
    print(
        f"  (42) as printed from (0.80, 0.085): cost {cost:.0f} (constraints kept: "
        f"{margin > -1e-6}), u = 0.26 from day {4 * top[0]} to day {4 * (top[-1] + 1)}"
    )


if __name__ == "__main__":
    main()
