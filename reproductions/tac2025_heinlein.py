"""Heinlein, Subramanian and Lucia, "Robust Model Predictive Control Exploiting Monotonicity
Properties", IEEE TAC 70(9), 2025 (read as arXiv 2408.17348v3): the cascade of stirred tanks of
Sec. V, Fig. 4 and Table I.

    python reproductions/tac2025_heinlein.py            # one tank, the first plans (1 min)
    python reproductions/tac2025_heinlein.py --full     # also three tanks and closed loops (10 min)
    python reproductions/tac2025_heinlein.py --loop 5 cuts worst [paper]   # one closed loop
    python reproductions/tac2025_heinlein.py --table DIR   # Table I from the authors' stored runs

``DIR`` is the folder ``CSTR`` of github.com/MoritzHein/RobMPCExploitMon. It has no licence, so ddma
ships neither its code nor its data; the stored runs are read without running anything in them.

The formula for the upper bounds in the authors' three scripts differs in two places from the one
printed in their supplementary material. ``paper`` in the output means: with these two slips, which
is how the numbers of Table I were made. Everything else uses the printed formula.

- *side product, first tank:* the outflow is multiplied by the lower bound of the concentration.
  The bound is still right, but too large.
- *temperature, second and later tanks:* the small reaction heat of the side reaction is used where
  the large one belongs. The true temperature can be higher than this bound.
"""

import argparse
import io
import pickle
import sys
import time
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.integrate import solve_ivp

from ddma.benchmarks import reactor_cascade as rc
from ddma.core import DataDrivenSystem, check_plan
from ddma.methods.embedding import EmbeddingSystem, natural_inclusion
from ddma.methods.monotone_mpc import BoxPlanner

HORIZON, STEPS = 35, 75
#: the cuts of the authors' scripts: 32, 16 and 4 pieces. State i of kind j has the number
#: j * tanks + i. For one tank the text of Sec. V says 4 parts in c_S and 2 in c_A; the script does
#: it the other way round, which gives much cheaper plans
CUTS = {1: [(4, 2), (2, 2), (3, 2), (0, 4)], 3: [(0, 4), (9, 4)], 5: [(15, 4)]}
#: constant disturbances (k1, k2, dH1, dH2): "worst" has the fastest reactions and the most heat
SCENARIOS = {
    "worst": [2.6, 2.6, -130.0, -65.0],
    "nominal": [2.0, 2.0, -100.0, -50.0],
    "largest": [2.6, 2.6, -70.0, -35.0],
    "smallest": [1.4, 1.4, -130.0, -65.0],
    "mildest": [1.4, 1.4, -70.0, -35.0],
}
#: Table I: cost against full knowledge (percent) without and with cuts
TABLE = {1: (149, 129), 3: (161, 114), 5: (142, 122)}


class PaperPlanner(BoxPlanner):
    """The planner with the upper bounds as in the authors' scripts. ``slips``: which of the two."""

    slips = ("side", "heat")

    def bounds(self, lo, hi, u):
        lower, upper = super().bounds(lo, hi, u)
        n, V = self.n // 5, rc.VOLUME / (self.n // 5)
        w_lo, w_hi = self.W.lo, self.W.hi
        upper = [upper[:, i] for i in range(self.n)]
        if "side" in self.slips:
            upper[3 * n] = upper[3 * n] + rc.FLOW / V * (hi[:, 3 * n] - lo[:, 3 * n])
        for i in range(1, n) if "heat" in self.slips else ():
            t = hi[:, 4 * n + i] + 273.15
            side = w_hi[n + i] * np.exp(-rc.E2 / (rc.GAS * t)) * hi[:, i] ** 2
            upper[4 * n + i] = (
                upper[4 * n + i] - (w_hi[3 * n + i] - w_lo[3 * n + i]) * side / rc.HEAT
            )
        return lower, np.stack(upper, axis=1)


def planner(tanks, cuts=False, paper=False, **options):
    """The planner of Sec. V: 35 steps, collocation with three points per hour."""
    system, (stage, final) = rc.cascade(tanks), rc.costs(tanks)
    given = dict(horizon=HORIZON, room=0.0, options={"tol": 1e-6, "max_iter": 1500})
    return (PaperPlanner if paper else BoxPlanner)(
        rc.decomposition, state_space=system.state_space, input_space=system.input_space,
        disturbance=system.disturbance.support, stage=stage, final=final, tau=rc.TAU,
        cuts=CUTS[tanks] if cuts else (), first_input=before(tanks), **given | options,
    )  # fmt: skip


def before(tanks):
    """The input before the first step."""
    return np.r_[np.zeros(2 * tanks), np.full(tanks, 60.0)]


def checked_model(tanks):
    """The model that checks the plans. It knows the vector field only: interval arithmetic and 20
    Runge-Kutta steps per hour, no decomposition function by hand."""
    s = rc.cascade(tanks)
    model = EmbeddingSystem(
        natural_inclusion(rc.field, s.n_x, s.n_u, s.n_w),
        time="continuous", tau=rc.TAU, W=s.disturbance.support, substeps=20,
    )  # fmt: skip
    return DataDrivenSystem(s.state_space, s.input_space, model=model.box_dynamics())


def hour(x, u, w):
    """The true state after an hour with constant input and disturbance."""

    def rate(_t, y):
        return rc.field(y[None], u[None], w[None])[0]

    return solve_ivp(rate, (0, rc.TAU), x, method="LSODA", rtol=1e-9, atol=1e-10).y[:, -1]


# --------------------------------------------------------------------------------- closed loops


class PathPlanner:
    """Ordinary predictive control: one path for one disturbance ``w``, no boxes. With the true
    ``w`` it is the "full knowledge" of Table I, with the nominal one its "nominal MPC"."""

    def __init__(self, tanks, w):
        s, (stage, final) = rc.cascade(tanks), rc.costs(tanks)
        n, m, N, K = s.n_x, s.n_u, HORIZON, 3
        t = np.r_[0.0, ca.collocation_points(K, "radau")]
        slope = np.zeros((K + 1, K + 1))
        for i in range(K + 1):
            p = np.poly1d([1.0])
            for j in range(K + 1):
                if j != i:
                    p *= np.poly1d([1.0, -t[j]]) / (t[i] - t[j])
            slope[i] = np.polyval(np.polyder(p), t)
        X, U = ca.SX.sym("X", n, N * K + 1), ca.SX.sym("U", m, N)
        last = ca.SX.sym("last", m)

        def row(e):
            out = np.empty((1, e.shape[0]), object)
            out[0] = [e[i] for i in range(e.shape[0])]
            return out

        cost, g = final(row(X[:, -1]))[0], []
        for k in range(N):
            cost += stage(row(X[:, k * K]), row(U[:, k]), row(U[:, k - 1] if k else last))[0]
            for j in range(1, K + 1):
                rate = rc.field(row(X[:, k * K + j]), row(U[:, k]), np.asarray(w, float)[None])[0]
                g.append(X[:, k * K : (k + 1) * K + 1] @ slope[:, j] - rc.TAU * ca.vertcat(*rate))
            for kind in (0, tanks) if tanks > 1 else ():
                g.append(rc.FEED - ca.sum1(U[kind : kind + tanks, k]))
        self.shape, self.last = (n, m, N, K), before(tanks)
        box, u_lo, u_hi = s.state_space, np.r_[np.zeros(2 * tanks), np.full(tanks, 20.0)], None
        u_hi = np.r_[np.full(2 * tanks, rc.FEED), np.full(tanks, 80.0)]
        self.low = np.r_[np.tile(box.lo, N * K + 1), np.tile(u_lo, N)]
        self.high = np.r_[np.tile(box.hi, N * K + 1), np.tile(u_hi, N)]
        rows = [e.numel() for e in g]
        self.limit = np.concatenate([np.full(r, np.inf if r == 1 else 0.0) for r in rows])
        program = {"x": ca.vertcat(ca.vec(X), ca.vec(U)), "p": last, "f": cost, "g": ca.vertcat(*g)}
        quiet = {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.tol": 1e-7}
        self.solver, self.guess = ca.nlpsol("path", "ipopt", program, quiet), None

    def input(self, x):
        """The first input of the best path from ``x``. A state above a limit starts there."""
        n, m, N, K = self.shape
        if self.guess is None:
            self.guess = np.r_[np.tile(x, N * K + 1), np.tile(self.last, N)]
        low, high = self.low.copy(), self.high.copy()
        low[:n] = high[:n] = x
        found = self.solver(
            x0=self.guess, p=self.last, lbx=low, ubx=high, lbg=np.zeros(len(self.limit)),
            ubg=self.limit,
        )  # fmt: skip
        self.guess = np.asarray(found["x"]).ravel()
        self.last = self.guess[n * (N * K + 1) :][:m]
        return self.last


def loop(tanks, w, control, steps=STEPS):
    """States, inputs and seconds per step; ``control(x)`` gives the input."""
    x, xs, us, ts = rc.start(tanks), [], [], []
    limits = rc.cascade(tanks).state_space
    for _ in range(steps):
        t = time.time()
        u = np.asarray(control(x), float)
        ts.append(time.time() - t)
        xs.append(x)
        us.append(u)
        x = hour(x, u, w)
        x = np.where(np.abs(x - np.clip(x, limits.lo, limits.hi)) < 1e-6,
                     np.clip(x, limits.lo, limits.hi), x)  # fmt: skip
    return np.array(xs), np.array(us), np.mean(ts)


def follow(plan):
    """The rule of the paper with ddma's rest of the plan: if the solver finds no new plan, the old
    one goes on."""
    state = {"plan": None, "k": 0, "failed": 0}

    def control(x):
        new = plan(x)
        if new is None:
            state["failed"] += 1
            state["k"] = state["plan"].place(state["k"] + 1)
        else:
            state.update(plan=new, k=0)
        u = state["plan"].rules[state["k"]].answer(x)
        plan.applied(u)
        return u

    control.state = state
    return control


def cost(tanks, xs, us):
    """The sum of eq. (10) over the run."""
    stage = rc.costs(tanks)[0]
    return float(np.sum(stage(xs, us, np.vstack([before(tanks), us[:-1]]))))


def closed_loop(tanks, cuts, paper, scenario):
    """One robust run and the one with full knowledge: a line of the output."""
    w = np.repeat(SCENARIOS[scenario], tanks)
    xs, us, _ = loop(tanks, w, PathPlanner(tanks, w).input)
    best = cost(tanks, xs, us)
    control = follow(planner(tanks, cuts, paper))
    xs, us, seconds = loop(tanks, w, control)
    share = 100 * cost(tanks, xs, us) / best
    print(
        f"  {tanks} tank(s), {'with' if cuts else 'without'} cuts, {scenario}"
        f"{', paper' if paper else ''}: cost {cost(tanks, xs, us):.1f}, full knowledge {best:.1f}, "
        f"{share:.0f} %; hottest {xs[:, 4 * tanks :].max():.1f} degrees, "
        f"most side product {xs[:, 3 * tanks : 4 * tanks].max():.3f}; "
        f"steps without a new plan: {control.state['failed']}"
    )
    print(f"  ({seconds:.2f} s per step)", file=sys.stderr)


# ------------------------------------------------------------------------------------- the parts


def slip():
    """One hour from a single state of the cascade with three tanks: the true temperature against
    both upper bounds."""
    n = 3
    x = np.r_[np.full(n, 0.7), np.zeros(2 * n), np.full(n, 0.02), np.full(n, 60.0)]
    u = np.r_[np.zeros(2 * n), np.full(n, 40.0)]
    w = np.repeat(SCENARIOS["worst"], n)
    W = rc.cascade(n).disturbance.support
    print("The bound on the temperature (three tanks, A at 0.7, no B, 60 degrees)")
    print(f"  true after an hour:       {np.round(hour(x, u, w)[4 * n :], 2)}")
    for name, kind in (("printed formula", BoxPlanner), ("authors' scripts", PaperPlanner)):
        bounds = kind.__new__(kind)
        bounds.d, bounds.n, bounds.W = rc.decomposition, 5 * n, W
        bounds._w = (W.lo[None], W.hi[None])

        def rate(_t, z, bounds=bounds):
            return np.hstack(bounds.bounds(z[None, : 5 * n], z[None, 5 * n :], u[None]))[0]

        end = solve_ivp(rate, (0, 1), np.r_[x, x], rtol=1e-9, atol=1e-10).y[:, -1]
        print(f"  at most, {name + ':':18} {np.round(end[-n:], 2)}")


def first_plans(sizes):
    """The first plan from the start, its cost and its proof."""
    print("\nThe first plan (35 hours, then a box that is kept)")
    for n in sizes:
        plan = planner(n, room=1e-4, elements=2)
        found = plan(rc.start(n))
        print(f"  {n} tank(s), {5 * n} states: {plan.status}, cost {plan.value:.1f}, first feeds "
              f"{np.round(found.rules[0].k0[: 2 * n], 2)}")  # fmt: skip
        proven = check_plan(checked_model(n), found)
        print(f"    proven from the vector field alone: {proven.guarantee.claim.specification}, "
              "for ever")  # fmt: skip


def table(folder):
    """Table I from the authors' stored runs."""
    print("\nTable I from the authors' runs: cost against full knowledge, without and with cuts")
    for n, printed in TABLE.items():
        rows = []
        for seed in range(55):
            runs = stored(Path(folder) / f"sampling_{n}tank" / f"sample_{seed:03d}.pkl")
            c = {k: cost(n, v["_x"], v["_u"]) for k, (v, _) in runs.items()}
            hot = {k: v["_x"][:, 4 * n :].max() for k, (v, _) in runs.items()}
            times = [runs[k][1] / STEPS for k in ("OL", "CL")]
            rows.append([c["OL"] / c["MPC_FK"], c["CL"] / c["MPC_FK"], *times, hot["OL"],
                         hot["CL"], hot["MPC_nom"]])  # fmt: skip
        rows = np.array(rows)
        a, b = rows.mean(axis=0), rows[:50].mean(axis=0)
        print(f"  {n} tank(s): {100 * a[0]:.1f} %, {100 * a[1]:.1f} % over all 55 runs, "
              f"{100 * b[0]:.1f} %, {100 * b[1]:.1f} % over the 50 random ones; printed "
              f"{printed[0]} %, {printed[1]} %; {a[2]:.2f} s, {a[3]:.2f} s per step")  # fmt: skip
        print(f"    hottest: {rows[:, 4].max():.2f}, {rows[:, 5].max():.2f}, nominal MPC "
              f"{rows[:, 6].max():.2f} degrees")  # fmt: skip


class _Skip:
    """Stands for every object of another library in a stored run."""

    def __new__(cls, *_a, **_k):
        return object.__new__(cls)

    def __init__(self, *_a, **_k):
        pass

    def __setstate__(self, state):
        self.state = state


class _Reader(pickle.Unpickler):
    """Reads arrays only: nothing else that a file names is imported or run."""

    def find_class(self, module, name):
        if name == "_reconstruct" and module.endswith("multiarray"):
            return np.zeros(0).__reduce__()[0]
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module.split(".")[0] in ("casadi", "do_mpc"):
            return _Skip
        raise pickle.UnpicklingError(f"not an array: {module}.{name}")


def stored(path):
    """The four runs of one file as ``(dict of arrays, seconds)``."""
    data = _Reader(io.BytesIO(Path(path).read_bytes())).load()
    return {k: (v[0].state, v[1]) for k, v in data.items()}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--loop", nargs="+", metavar="TANKS cuts|none SCENARIO [paper]")
    parser.add_argument("--table", metavar="DIR")
    args = parser.parse_args(argv)
    if args.table:
        return table(args.table)
    if args.loop:
        tanks, cuts, scenario, *more = args.loop
        return closed_loop(int(tanks), cuts == "cuts", "paper" in more, scenario)
    slip()
    first_plans((1, 3) if args.full else (1,))
    print("\nClosed loops, 75 hours with a constant disturbance")
    closed_loop(1, False, False, "worst")
    if args.full:
        closed_loop(1, False, True, "worst")
        closed_loop(3, False, False, "worst")


if __name__ == "__main__":
    main()
