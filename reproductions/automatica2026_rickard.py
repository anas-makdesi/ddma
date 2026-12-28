"""Rickard, Abate and Margellos (Automatica 185, 2026, 112798), Section 6: certificates for one new
run from 1000 recorded ones, beside the plain count of good runs.

For each example, over 5 sets of 1000 runs with beta = 1e-5 (DC motor: 0.01):

- the plain count, with the paper's rule (beta / N, since the paper allows for a goal chosen later)
  and with the limit of Clopper and Pearson for a goal fixed before (beta);
- a polynomial found run by run (our choice of function, a published rule for the number);
- the same search on the first 100 runs only, then a count of the other 900 (split);
- with ``--networks`` the paper's own way, a network by subgradient steps (about 10 minutes on 4
  cores). Its last digits depend on the processor, so check_numbers.py leaves it out.

The spiral is the one of the authors' program, x1 - 0.5 x2, x2 + 0.5 (x1 - x2). The paper prints
half of T_d = 0.1 instead of 0.5; with 0.05 no run of the partly unsafe example is bad, although the
paper reports about 1 %. The last lines show both.

Run:  python reproductions/automatica2026_rickard.py [--networks]
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import save

from ddma.core import Box, Ellipsoid, RunGoal, count_bound, count_runs
from ddma.methods.run_certificates import (
    check_run_certificate,
    find_run_certificate,
    train_run_certificate,
)

N, REPEATS, NEW = 1000, 5, 20_000


def spiral(x, h=0.5):
    return np.stack([x[0] - h * x[1], x[1] + h * (x[0] - x[1])])


def chain(x):
    row = np.array([576, 2400, 4180, 3980, 2273, 800, 170, 20.0])
    return x + 0.1 * np.vstack([x[1:], -(row @ x)[None]])


def motor(x):
    return np.stack([x[0] - x[0] - 0.01 * x[1], x[1] + 0.01 * x[0] - x[1]])


def four(x):
    a, b, c, d = x
    a_next, b_next = a + 0.1 * (0.2 * a * b - 0.5 * c * d), b + 0.1 * np.cos(d)
    c_next, d_next = c + 0.001 * np.sqrt(np.abs(a)), d + 0.1 * (np.sin(d) - a - b * b)
    return np.stack([a_next, b_next, c_next, d_next])


TOP, LEFT = Box([-1, 4], [1, 4.5]), Box([-5, -1], [-4.5, 1])
AREA, DISC = Box([-5, -5], [5, 5]), Ellipsoid(np.eye(2), [0, 0])
#: the unsafe set x1 + x2^2 <= 0 inside [-2, 2]^4 lies in this box
CURVED = Box([-2, -np.sqrt(2), -2, -2], [0, np.sqrt(2), 2, 2])

#: map, start, goal, beta, degree, hidden layers, printed: bound, by the count, seconds
EXAMPLES = {
    "reach": (spiral, TOP, RunGoal(100, target=DISC, state_set=AREA), 1e-5, 2, (5, 5),
              (0.026, 0.018, 16597)),
    "safety": (spiral, TOP, RunGoal(100, avoid=LEFT), 1e-5, 2, (5, 5), (0.052, 0.018, 7924)),
    "reach and avoid": (spiral, TOP, RunGoal(100, avoid=LEFT, target=DISC, state_set=AREA), 1e-5, 6,
                        (5, 5), (0.037, 0.018, 20120)),
    "partly unsafe": (spiral, TOP, RunGoal(50, avoid=Box([-5, -2], [-4, 2])), 1e-5, 6, (5, 5),
                      (0.388, 0.042, 17971)),
    "eight states": (chain, Box([0.9] * 8, [1.1] * 8),
                     RunGoal(50, avoid=Box([-2.2] * 8, [-1.8] * 8)), 1e-5, 1, (10, 10),
                     (0.019, 0.018, 0.273)),
    "DC motor": (motor, Box([0.1, 0.1], [0.4, 0.55]),
                 RunGoal(100, avoid=Box([0.45, 0.6], [0.5, 1])), 0.01, 1, (5,), (0.01, None, 1.4)),
    "four states": (four, Box([0.75, 1.5, 1.5, 1.5], [1, 2, 2, 2]), RunGoal(40, avoid=CURVED), 1e-5,
                    2, (5, 5), (0.02039, None, None)),
}  # fmt: skip


def record(f, start, steps, n, seed):
    x = np.random.default_rng(seed).uniform(start.lo, start.hi, (n, start.lo.size)).T
    out = [x]
    for _ in range(steps):
        x = f(x)
        out.append(x)
    return np.array(out).transpose(2, 0, 1)


def one(job):
    name, seed, network = job
    f, start, goal, beta, degree, hidden, _ = EXAMPLES[name]
    runs, new = record(f, start, goal.steps, N, seed), record(f, start, goal.steps, NEW, 10**6)
    t = time.perf_counter()
    if network:
        r = train_run_certificate(runs, start, goal, hidden=hidden, beta=beta, seed=seed)
    else:
        r = find_run_certificate(runs, start, goal, degree=degree, beta=beta)
    seconds = time.perf_counter() - t
    c, split = r.count, {}
    if not network:
        first = find_run_certificate(runs[:100], start, goal, degree=degree, beta=beta)
        split = {"split": check_run_certificate(first.certificate, runs[100:], beta).risk}
    return {**split, "bound": r.risk, "size": len(r.used) + len(r.missed), "seconds": seconds,
            "bad": c.bad, "count": c.risk, "count_paper": count_bound(c.bad, N, beta / N),
            "new_not_explained": float(np.mean(~r.certificate.explains(new))),
            "new_bad": float(np.mean(~goal.met(new)))}  # fmt: skip


def table(network):
    jobs = [(name, 100 + s, network) for name in EXAMPLES for s in range(REPEATS)]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(one, jobs))
    out = {}
    print("network, by subgradient steps" if network else "polynomial, found run by run")
    print("example          bound (std)     paper  | count  paper's rule  paper  | new runs: not "
          "explained, bad" + ("" if network else "  | split"))  # fmt: skip
    for k, name in enumerate(EXAMPLES):
        rows = found[k * REPEATS : (k + 1) * REPEATS]
        m = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        m["std"], m["sizes"] = float(np.std([r["bound"] for r in rows])), [r["size"] for r in rows]
        bound, count, _ = EXAMPLES[name][-1]
        split = "" if network else f"           | {m['split']:.3f}"
        print(f"{name:16} {m['bound']:.3f} ({m['std']:.3f})   {bound:.3f}  | {m['count']:.3f}  "
              f"{m['count_paper']:.3f}         {count or '-':5}  | {m['new_not_explained']:.3f}, "
              f"{m['new_bad']:.3f}{split}")  # fmt: skip
        assert all(r["new_not_explained"] <= r["bound"] for r in rows)
        out[name] = m
    print("(timing) seconds per certificate: "
          + ", ".join(f"{m['seconds']:.1f}" for m in out.values()))  # fmt: skip
    return out


def steps():
    """Bad runs in the partly unsafe example for the printed step and the authors' one."""
    _, start, goal, *_ = EXAMPLES["partly unsafe"]
    out = {}
    for h in (0.05, 0.5):
        X = record(lambda x, h=h: spiral(x, h), start, goal.steps, NEW, 7)
        out[str(h)] = count_runs(X, goal).bad / NEW
        print(f"partly unsafe, step {h}: {out[str(h)]:.3f} of the runs are bad (paper: 0.011)")
    return out


def main():
    network = "--networks" in sys.argv
    out = {"table": table(network)}
    if not network:
        out["steps"] = steps()
    save("automatica2026_rickard" + ("_networks" if network else ""), out)


if __name__ == "__main__":
    main()
