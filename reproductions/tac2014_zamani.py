"""Zamani, Mohajerin Esfahani, Majumdar, Abate and Lygeros, IEEE TAC 59 (2014), Sec. VI: grid
abstractions of a random pendulum and a random DC motor (M4.11, #32).

Source: `zamani2014symbolic`, read in the author's copy of the published paper
(arXiv 1302.3868v1 has the same examples).

What runs here, for each example: the numbers printed in the paper from the paper's formulas, then
the same task with ddma's corrected bounds (theory page R-0109), then random runs under the plan.

Found:

- DC motor: the decay rate, the size of the grid, the smallest grid precision without noise (0.08)
  and the 79 % of Prop. 5.7 are reproduced. The precision 1 at the spacing 0.01 is true: ddma's
  bound is 0.50, and a spacing of 0.12 is enough. The 70 % of Prop. 5.9 is not: its condition
  cannot hold for the Lyapunov function used; the corrected bound is 54 %.
- Pendulum: the printed Lyapunov function does not decay for the printed parameters. With another
  matrix the printed precision 0.085 is reached, on a grid with a spacing twice the paper's. The
  printed 70 % and 92 % over whole runs come out as 53 % and 90 % with the corrected bound.

Run:  python reproductions/tac2014_zamani.py
"""

from __future__ import annotations

import numpy as np

from ddma import benchmarks
from ddma.benchmarks.random_motion_zamani import pendulum_jacobian
from ddma.core import Box
from ddma.methods.moment_symbolic import build_moment_model, moment_certificate

#: ddma's choice: the Jacobian bounds hold up to this angle. The runs start within 1 rad and
#: may go beyond
ANGLE = 1.2


def title(text):
    print(f"\n{text}\n" + "-" * len(text))


def distance(X, box):
    """Distance of each row to a box in the maximum norm."""
    return np.max(np.maximum(np.maximum(box.lo - X, X - box.hi), 0.0), axis=-1)


def simulate(b, plan, runs=1000, steps=300, seed=0):
    """Runs under the plan at the sampling instants, shape (steps + 1, runs, 2)."""
    n = len(plan.choices)
    rng = np.random.default_rng(seed)
    _, X = b.system.simulate(rng, plan.x0, plan.times[-1], n * steps, inputs=plan.signal, runs=runs)
    return X[::steps]


# ---------------------------------------------------------------- the paper's formulas
def printed_noise_gap(A, B, sigmas, P, t, radius_x, radius_u, norm=np.inf) -> float:
    """h of Cor. 3.11 for a linear system, as printed; ``norm`` is the norm of the matrices."""
    from scipy.linalg import expm

    s = np.linspace(0.0, t, 2000)
    E = np.array([expm(A * v) for v in s])
    grow = np.linalg.norm(E, norm, axis=(1, 2)) * radius_x
    push = np.linalg.norm(E @ B, norm, axis=(1, 2))
    ds = s[1]
    u_part = np.concatenate([[0.0], np.cumsum((push[1:] + push[:-1]) * ds / 2)]) * radius_u
    y = (grow + u_part) ** 2
    w = np.linalg.eigvalsh(P)
    noise = np.linalg.eigvalsh(sum(S.T @ P @ S for S in sigmas))[-1]
    kappa = best_rate(A, sigmas, P)
    return len(A) * noise * np.exp(-kappa * t) / w[0] * float(np.sum((y[1:] + y[:-1]) * ds / 2))


def best_rate(A, sigmas, P) -> float:
    """The largest kappa of the matrix inequality (III.6)."""
    from scipy.linalg import eigh

    Q = P @ A + A.T @ P + sum(S.T @ P @ S for S in sigmas)
    return -float(eigh(Q, P, eigvals_only=True)[-1])


def bisimulation_function(A, sigmas, corners) -> float:
    """Prop. 5.7: the smallest largest value of :math:`\\sqrt{\\varphi(x, x)}` over the corners,
    for quadratic :math:`\\varphi` with (39) and (40) of `julius2009approximations`."""
    import cvxpy as cp

    n = len(A)
    zero, eye = np.zeros((n, n)), np.eye(n)
    AA = np.block([[A, zero], [zero, A]])
    noise = [np.block([[S, zero], [zero, zero]]) for S in sigmas]
    C = np.hstack([eye, -eye])
    X, t = cp.Variable((2 * n, 2 * n), symmetric=True), cp.Variable()
    Q = AA.T @ X + X @ AA + sum(S.T @ X @ S for S in noise)
    cons = [X - C.T @ C >> 0, (Q + Q.T) / 2 << 0]
    cons += [np.r_[x, x] @ X @ np.r_[x, x] <= t for x in corners]
    cp.Problem(cp.Minimize(t), cons).solve(solver="CLARABEL")
    return float(np.sqrt(t.value))


# ---------------------------------------------------------------- the DC motor
def motor():
    b = benchmarks.get("dc_motor_zamani")
    s, P = b.system, b.setup["M"]
    tau, eta = b.setup["tau"], b.setup["spacing"]
    title("DC motor (Sec. VI-B): the paper's formulas")
    kappa = best_rate(s.A, s.F, P)
    print(f"decay rate of the printed matrix      {kappa:8.3f}   printed 40")
    w = np.linalg.eigvalsh(P)
    slope = w[-1] / np.sqrt(w[0])  # gamma-hat of (V.2) for (III.3), q = 1
    shrink = 1 - np.exp(-kappa / 2 * tau)
    print(
        f"precision without noise, (V.7)        {slope * eta / shrink / np.sqrt(w[0]):8.3f}"
        "   printed 0.08"
    )
    for norm, name in ((np.inf, "maximum norm"), (2, "2-norm      ")):
        root_h = np.sqrt(printed_noise_gap(s.A, s.B, s.F, P, tau, 5.0, 0.5, norm))
        room = np.sqrt(w[0]) * shrink / slope - root_h
        print(
            f"{name}: sqrt(h) of Cor. 3.11, spacing for precision 1 by (V.4)   "
            f"{root_h:.4f}, {room:.4f}   printed 0.01"
        )
    root = bisimulation_function(s.A, s.F, [(5, 5), (5, -5)])
    print(f"Prop. 5.7 without input, level 1      {1 - root - 0.08:8.3f}   printed 0.79")
    print(
        f"Prop. 5.9 with the printed alpha      "
        f"{np.exp(-0.6917 / (2 * w[0] ** 0.5 * (1 - 0.08))):8.3f}"
        "   printed 0.70 (not valid, see below)"
    )

    title("DC motor: ddma's bounds")
    U = b.setup["inputs"][:, None]
    c = moment_certificate(s, M=P)
    m = build_moment_model(s, c, U, b.setup["domain"], tau=tau, spacing=eta)
    print(
        f"grid points and inputs                {m.n_states} x {m.n_inputs}   printed 1002001 x 11"
    )
    print(f"sqrt(h), exact                        {np.sqrt(m.noise_gap):8.4f}")
    print(f"precision at the printed spacing      {m.epsilon:8.4f}   printed 1")
    print(
        f"largest spacing for precision 1       {c.max_spacing(1.0, tau, m.noise_gap):8.4f}   "
        "printed 0.01"
    )
    goal, limits = b.spec.sets["goal"], b.spec.sets["limits"]
    p = m.plan_visits(
        b.sets["X0"].lo, [], stay=m.cells_in(goal), safe=m.cells_in(limits), stay_steps=200
    )
    reach = int(np.argmax(np.all((p.points >= goal.lo) & (p.points <= goal.hi), axis=1)))
    print(f"the plan enters the goal after        {p.times[reach]:8.2f} s")
    one = m.plan(p.x0, p.choices[:100])
    print(f"average gap along 1 s of the plan     {one.average_gap.max():8.4f}")
    print(f"all instants of 1 s within 1          {one.probability_all(1.0):8.3f}   printed 0.70")
    X = simulate(b, one)
    gap = np.max(np.abs(X - one.points[:, None]), axis=2)
    print(f"1000 runs: average gap                {np.sqrt(np.mean(gap**2, 1)).max():8.4f}")
    print(f"1000 runs: all instants within 1      {np.mean(gap.max(0) < 1):8.3f}")
    print(
        "average distance to the goal after it is entered, to the limits (Fig. 4)   "
        f"{distance(X[reach:], goal).mean(1).max():.3f}, {distance(X, limits).mean(1).max():.3f}"
    )


# ---------------------------------------------------------------- the pendulum
def pendulum():
    b = benchmarks.get("pendulum_zamani")
    s, P, tau = b.system, b.setup["M"], b.setup["tau"]
    kappa, want = b.reported["kappa"], b.reported["smallest_precision"]
    title("Pendulum (Sec. VI-A): the paper's formulas")
    sigma = [0.03 * np.eye(2)]
    rate = min(best_rate(J, sigma, P) for J in pendulum_jacobian(1.0))
    print(f"decay rate of the printed matrix      {rate:8.3f}   printed {kappa} (it grows)")
    shrink = 1 - np.sqrt(3 * np.exp(-kappa * tau))
    root_h = want["Thm. 5.3"] * shrink
    print(f"sqrt(h) that gives the printed 0.0778 {root_h:8.4f}")
    # Lemma 3.10 with the parameters of the example: q = 2, one noise, |x| and |u| in max norm
    w = np.linalg.eigvalsh(P)
    root_P = np.max(np.sum(np.abs(_sqrt(P)), axis=1)) ** 2
    gain = 1 / (0.6 * 0.5**2)
    h = (
        2
        * root_P
        * 4
        * 0.03**2
        * np.exp(-kappa * tau)
        / (w[0] ** 2 * kappa)
        * (
            w[-1] * (1 - np.exp(-kappa * tau / 2))
            + root_P * gain**2 * 1.5**2 * tau / (np.e * kappa)
        )
    )
    print(f"sqrt(h) of Lemma 3.10                 {np.sqrt(h):8.4f}   (not the value used)")
    # Lemma 3.8, (IX.7), with the printed beta(r, s) = 3 exp(-kappa s) r and gamma(r) = 3.49 r
    # and the bound 2 P on the second derivative; the input enters as |u| or as |u|^2
    fade = np.exp(-kappa * tau)
    both = [
        np.sqrt(2 * root_P * 0.03**2 * fade * (3 * (1 - fade) / kappa + 3.49 * r * tau) / 1.2)
        for r in (1.5, 1.5**2)
    ]
    print(f"sqrt(h) of Lemma 3.8, input |u|, |u|^2 {both[0]:7.4f}, {both[1]:.4f}   (nor these)")
    print(f"spacing for precision 0.085, (V.8)    {0.085 * shrink - root_h:8.4f}   printed 0.0033")
    # the level counts from the precision 0.005 without noise; the right alpha is 2 * 0.0009 * 3.6
    for T, level, said in ((15, 0.5, 0.92), (27, 0.31, 0.70)):
        old, new = (
            np.exp(-alpha * T / (2 * 1.2 * (level - 0.005) ** 2))
            for alpha in (0.0032, 2 * 0.03**2 * 3.6)
        )
        print(
            f"Prop. 5.9, {T} s, level {level:<4}           {old:8.3f}   printed {said:.2f} "
            f"(with the right alpha {new:.3f})"
        )

    title("Pendulum: ddma's bounds")
    region = Box([-ANGLE, -np.inf], [ANGLE, np.inf])
    c = moment_certificate(s, jacobian=pendulum_jacobian(ANGLE), region=region, share=0.95)
    print(f"decay rate of another matrix, up to {ANGLE} rad  {c.kappa:.2f}")
    U, D = b.setup["inputs"][:, None], b.setup["domain"]
    fine = build_moment_model(s, c, U, D, tau=tau, spacing=b.setup["spacing"], substeps=60)
    print(
        f"grid points and inputs                {fine.n_states} x {fine.n_inputs}"
        "   printed 370881 x 7"
    )
    print(f"sqrt(h)                               {np.sqrt(fine.noise_gap):8.4f}")
    print(f"precision at the printed spacing      {fine.epsilon:8.4f}   printed 0.085")
    room = c.max_spacing(0.085, tau, fine.noise_gap)
    print(f"largest spacing for precision 0.085   {room:8.4f}   printed 0.0033")
    m = build_moment_model(s, c, U, D, tau=tau, spacing=0.006, substeps=60)
    print(f"spacing 0.006: grid points, precision {m.n_states}, {m.epsilon:.4f}")
    W1, W2 = b.spec.sets["W1"], b.spec.sets["W2"]
    # inside the sets by one spacing, so that the plan does not rest on the edge
    p = m.plan_visits(
        np.zeros(2), [m.cells_in(W1), m.cells_in(W2)], stay=m.cells_in(W1), stay_steps=20
    )
    print("inputs of the plan                    " + " ".join(f"{u:g}" for u in p.inputs[:6, 0]))
    print("planned angles                        " + " ".join(f"{x:.3f}" for x in p.points[:6, 0]))
    for T, level, said in ((27, 0.31, 0.70), (15, 0.5, 0.92)):
        q = m.plan(p.x0, p.choices[: T // 3])
        print(
            f"all instants of {T} s within {level:<4}      {q.probability_all(level):8.3f}   "
            f"printed {said:.2f}"
        )
    for level, said in ((0.28, 0.70), (0.6, 0.86)):
        print(
            f"one instant within {level:<4}              {p.probability_at(level).min():8.3f}   "
            f"printed {said:.2f}"
        )
    q = m.plan(p.x0, p.choices[:9])
    X = simulate(b, q, steps=1200)
    gap = np.max(np.abs(X - q.points[:, None]), axis=2)
    print(f"1000 runs: average gap                {np.sqrt(np.mean(gap**2, 1)).max():8.4f}")
    print(f"1000 runs: all instants within 0.31   {np.mean(gap.max(0) < 0.31):8.3f}")
    end = np.sqrt(np.mean(distance(X[-1], W1) ** 2))
    print(f"average distance to W1 at the end (Fig. 2) {end:.4f}")
    print(f"largest angle in the runs at the instants  {np.abs(X[..., 0]).max():.3f} rad")


def _sqrt(P):
    w, V = np.linalg.eigh(P)
    return (V * np.sqrt(w)) @ V.T


if __name__ == "__main__":
    print("Zamani et al. 2014: random systems and grids without noise")
    motor()
    pendulum()
