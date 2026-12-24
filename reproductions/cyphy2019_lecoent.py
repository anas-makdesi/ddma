"""Le Coent and Fribourg, "Guaranteed optimal reachability control of reaction-diffusion equations
using one-sided Lipschitz constants and model reduction", CyPhy 2019, LNCS 11971, 181-202, 2020
(read as arXiv:1907.12155v3), Examples 1 and 2 and Tables 1 and 2, recomputed with
``ddma.methods.reaction_diffusion``.

y_t = sigma y_xx + y (1 - y)(y - 0.3) on [0, 4], both boundary values equal and switched every
0.1 time units among 0, 0.2, ..., 1; start 0.8 x / L + 0.1 (1 - x / L), goal y = 0.3 at T = 2.

1. The constants of Example 1 (5 space points).
2. Table 1: the final distance of the plans for words of 1, 2 and 4 modes, on 5 points and on 10,
   and Table 2: the distance after the projection.
3. Theorem 3 (error between 10 and 5 points): a counterexample and the corrected bound.
4. (Not in the paper.) The same plans certified on 10, 20 and 40 points.
5. (Not in the paper.) The error bound of the plan next to the symbolic model of Girard, Pola and
   Tabuada 2010 on the same grid.

Run: ``python reproductions/cyphy2019_lecoent.py`` (about half a minute).
"""

from __future__ import annotations

import numpy as np

from ddma.methods.reaction_diffusion import (
    HorizonPlanner,
    Reaction,
    SpaceReduction,
    bistable_reaction,
    certify_plan,
    pair_average,
    reaction_diffusion,
    source_substep_limit,
)

LEVELS = [0, 0.2, 0.4, 0.6, 0.8, 1]
TAU, LENGTH, GOAL = 0.1, 4.0, 0.3
PRINTED = {  # Table 1 (5 points, 10 points) and Table 2, per sigma and word length
    (1.0, 1): (0.27642, 0.39904, 0.67429),
    (1.0, 2): (0.44496, 0.50092, 0.27501),
    (1.0, 4): (0.15294, 0.16738, 0.31385),
    (0.5, 1): (0.33869, 0.50251, 0.77322),
    (0.5, 2): (0.39068, 0.58500, 0.72322),
    (0.5, 4): (0.22024, 0.31440, 0.21481),
}
REACTION = bistable_reaction(0.3)


def equation(points, sigma=1.0):
    return reaction_diffusion(points, REACTION, LEVELS, sigma=sigma, length=LENGTH)


def start(points):
    s = np.arange(1, points + 1) / (points + 1)
    return 0.8 * s + 0.1 * (1 - s)


def constants():
    D = equation(5)
    lam, C, e0 = D.one_sided_lipschitz, D.lipschitz * D.speed, np.sqrt(5) / 30
    print(f"1. lambda {lam:.4f} (printed -0.322); C = sup L |f| {C:.1f} (printed 10.33 to 11.85)")
    print(f"   sup |f| alone: {D.speed:.2f}")
    G = [source_substep_limit(1 / 30, c, -0.322) for c in (11.85, 10.33)]
    print(
        f"   longest Euler step, printed constants, e0 = 1/30: {G[0]:.5f} to {G[1]:.5f} "
        "(printed 0.00155 to 0.00178)"
    )
    own = source_substep_limit(e0, C, lam)
    print(
        f"   the same with ddma's constants and e0 = sqrt(5)/30: {own:.5f}"
        " (the paper steps by 0.001)"
    )
    for n in (100, 200):
        rho = D.euler_error(TAU, n)
        print(
            f"   {n} steps per period: Euler error at most {rho:.5f}; from e0 = {e0:.4f} "
            f"to at most {np.exp(lam * TAU) * e0 + rho:.4f} after a period"
        )


def tables():
    print("2. final distance to the goal, ddma (printed)")
    print(
        "   sigma word | 5 points          | proven <= | 10 points         | sqrt(2) x pair means"
    )
    plans = {}
    for (sigma, word), (t1, t2, t3) in PRINTED.items():
        coarse, fine = equation(5, sigma), equation(10, sigma)
        planner = HorizonPlanner(coarse, TAU, cells=15, substeps=200, word=word)
        plan = planner.plan(start(5), 20, GOAL)
        plans[sigma, word] = plan
        c = certify_plan(fine, start(10), plan.modes, GOAL, tau=TAU, substeps=1000)
        source_projection = np.sqrt(2) * pair_average(5) @ c.states[-1]
        print(
            f"   {sigma:<5g} {word:<4d} | {plan.certificate.distance:.3f} ({t1:.5f})   | "
            f"{plan.upper:.3f}     | {c.distance:.3f} ({t2:.5f})   | "
            f"{np.linalg.norm(source_projection - GOAL):.3f} ({t3:.5f})"
        )
    for word in (1, 2, 4):
        planner = HorizonPlanner(equation(5), TAU, cells=15, substeps=200, word=word)
        k = 20 // word
        print(
            f"   word {word}, sigma 1: optimal within {2 * planner.precision(k)[-1]:.2f} (ddma), "
            f"{(2 * k + 1) * planner.rounding:.2f} (Theorem 2)"
        )
    print(
        "   the goal itself, projected as in Table 2, is "
        f"{np.linalg.norm(np.sqrt(2) * pair_average(5) @ np.full(10, GOAL) - GOAL):.3f} away"
    )
    return plans


def theorem_3():
    f = Reaction(lambda y: 0.3 - y, (-1, -1), 0.0)
    fine = reaction_diffusion(2, f, [0.3], length=3)
    coarse = reaction_diffusion(1, f, [0.3], length=3)
    P = np.sqrt(2) * pair_average(1)
    w = np.full(2, 0.3)
    error = abs(float((P @ w)[0]) - coarse.euler(P @ w, 0, 20, 2000)[0, 0])
    K2 = np.abs(P @ fine.A - coarse.A @ P).sum()  # attained at (1, 1): entries of one sign
    bound = K2 / -coarse.one_sided_lipschitz
    print(f"3. f(y) = 0.3 - y, 2 and 1 points: error {error:.4f}, bound of Theorem 3 {bound:.4f}")
    a, b = equation(10), equation(5)
    corners = np.array(np.meshgrid(*[[0.0, 1.0]] * 10)).reshape(10, -1)
    for name, factor in (("as printed", np.sqrt(2)), ("with means", 1)):
        P = factor * pair_average(5)
        K2 = np.linalg.norm((P @ a.A - b.A @ P) @ corners, axis=0).max()
        print(
            f"   Example 2, the paper's formula, projection {name}: "
            f"{K2 / -b.one_sided_lipschitz:.1f} (printed 17.9)"
        )
    for name, projection in (("pair means", pair_average(5)), ("interpolation", None)):
        R = SpaceReduction(a, b, projection)
        print(
            f"   Example 2, {name}: corrected bound {R.error_bound:.1f}; largest possible distance "
            f"{np.sqrt(5):.2f}"
        )


def fine_grids(plans):
    print("4. plan of 4-mode words made on 5 points, final distance / sqrt(points)")
    modes = plans[1.0, 4].modes
    for points, substeps in ((5, 200), (10, 1000), (20, 4000), (40, 16000)):
        c = certify_plan(
            equation(points), start(points), modes, GOAL, tau=TAU, substeps=substeps,
            radius=0.05 * np.sqrt(points),
        )  # fmt: skip
        s = np.sqrt(points)
        print(
            f"   {points:2d} points: simulated {c.distance / s:.4f}, proven <= {c.upper / s:.4f} "
            f"for all starts in the cube within 0.05 (at the end within {c.radius[-1] / s:.4f})"
        )


def girard_model():
    print("5. error between the equation and the grid model after j periods, sigma 1")
    P = HorizonPlanner(equation(5), TAU, cells=15, substeps=200)
    e = P.precision(20)
    limit = (P.rounding + P.euler_error) / -np.expm1(P.diffusion.one_sided_lipschitz * TAU)
    print(
        "   5 points, 15 cells: "
        + ", ".join(f"{e[j]:.3f} (j = {j})" for j in (0, 5, 10, 20))
        + f"; Girard et al., all times: {limit:.3f}"
    )
    small = HorizonPlanner(equation(2), TAU, cells=60, substeps=50)
    model = small.symbolic_model()
    index = model.index_of(small.points(small.nearest(start(2)[None])))
    value = np.linalg.norm(model.points - GOAL, axis=1)
    for _ in range(20):
        value = value[model.successor].min(axis=1)
    plan = small.plan(start(2), 20, GOAL)
    print(
        "   2 points, 60 cells: best distance in the model of Girard et al. "
        f"{value[index][0]:.4f} ({model.n_states} states), in ddma's planner "
        f"{plan.grid_value:.4f} (at most {max(plan.layers)} states per stage)"
    )
    print(
        f"   precision {model.eps:.3f} and {small.precision(20)[-1]:.3f}; plan proven to end "
        f"within {plan.upper:.4f}, no plan within {plan.lower:.4f}"
    )


if __name__ == "__main__":
    constants()
    found = tables()
    theorem_3()
    fine_grids(found)
    girard_model()
