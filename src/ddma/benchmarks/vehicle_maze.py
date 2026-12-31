"""C2 vehicle in a maze: ``vehicle_patrol_reissig``, ``vehicle_reach_ajeleye``,
``vehicle_reach_kazemi``, and the small course ``vehicle_reach_course`` (made by ddma).

Source: Reissig, Weber, Rungger [reissig2017feedback], Section IX-A (origin; the bicycle model
of their ref. [47, Ch. 2.4]). The state :math:`x = (x_1, x_2, x_3)` is the position and the
orientation, the input :math:`u = (u_1, u_2) \\in U = [-1, 1]^2` the rear wheel velocity and
the steering angle, and

.. math::

    \\dot x = f(x, u) + w, \\quad f(x, u) = \\begin{pmatrix}
    u_1 \\cos(\\alpha + x_3) / \\cos \\alpha \\\\
    u_1 \\sin(\\alpha + x_3) / \\cos \\alpha \\\\
    u_1 \\tan u_2 \\end{pmatrix}, \\quad \\alpha = \\arctan(\\tan(u_2) / 2).

The vehicle moves in a maze of 15 box obstacles in the plane (any orientation). The papers
draw the obstacles only (Fig. 6 of the origin; Fig. 2 of [ajeleye2023datadriven]; Figs. 3, 4
of [kazemi2024datadriven]); the coordinates are those of the SCOTS vehicle example
[rungger2015scotsvehicle], which match the three figures. The target
:math:`[9, 9.51] \\times [0, 0.51]` of the reach-avoid variants is printed in both papers
(and is the target of that example).

Three entries share the model and the maze; they differ in the experiment of their source:

- ``vehicle_patrol_reissig`` ([reissig2017feedback], Sec. IX-A, eq. (28)): no disturbance,
  :math:`\\tau = 0.3`, start :math:`(0.4, 0.4, 0)`, visit :math:`[0, 0.5]^2 \\times \\mathbb{R}`
  and :math:`[9, 9.5] \\times [0, 0.5] \\times \\mathbb{R}` infinitely often, never touching an
  obstacle (an LTL specification). The state set is :math:`\\mathbb{R}^3`, with
  :math:`f` periodic in :math:`x_3` (period :math:`2\\pi`). The source's abstraction and the
  numbers it reports are in ``setup`` and ``reported``; ``reproductions/tac2017_reissig.py``
  recomputes the transition counts.
- ``vehicle_reach_ajeleye`` ([ajeleye2023datadriven], Sec. IV, eq. (17)): the disturbance
  :math:`w = \\lambda(t) \\in [-\\bar\\lambda, \\bar\\lambda]`,
  :math:`\\bar\\lambda = (0.15, 0.15, 0.015)`, :math:`\\tau = 0.25`, start :math:`(0, 0.2, 0)`,
  reach the target avoiding the obstacles.
- ``vehicle_reach_kazemi`` ([kazemi2024datadriven], Sec. VI-B, eq. (20)): the disturbance
  only on :math:`\\dot x_1`, :math:`|w| \\le \\bar w_1 = 0.01` (the source also runs
  :math:`\\bar w = 0`), start :math:`(0, 1.2, 0)`, reach the target avoiding the obstacles.

- ``vehicle_reach_course`` (made by ddma, **not from a paper**): the same vehicle and
  disturbance as ``vehicle_reach_kazemi`` (:math:`\\tau = 0.3`, :math:`|w_1| \\le 0.01` on
  :math:`\\dot x_1`) on a small course, :math:`X = [0, 3]^2 \\times [-2, 2]`, one obstacle
  :math:`[1.2, 1.8] \\times [0, 1.8]` (any orientation), target
  :math:`[2.2, 2.8] \\times [0.2, 0.8]`, start :math:`(0.5, 0.5, 0)`, inputs
  :math:`\\{0, \\pm 0.45, \\pm 0.9\\}^2`. It exists so that every growth-bound method,
  including the slow ones, can be compared on the same grid and data in minutes; the
  model-based reference wins the start on a 25 x 25 x 21 grid with centres on the bounds.

Why these entries (a ddma judgement, not from a source): the vehicle is not monotone, so the
monotone methods of the cruise-control entries do not apply as they are, while the entries
are the case studies of the growth-bound methods. They balance the suite, whose other
entries were chosen for monotone methods.
"""

import numpy as np

from ..core.geometry.sets import UnionSet
from ..core.system.statespace import ContinuousTimeSystem
from ._record import Benchmark, Box, FiniteSet, Source, Specification

#: the obstacles as (x1 lo, x1 hi, x2 lo, x2 hi), in the order of [rungger2015scotsvehicle]
OBSTACLES_2D = (
    (1.0, 1.2, 0.0, 9.0),
    (2.2, 2.4, 0.0, 5.0),
    (2.2, 2.4, 6.0, 10.0),
    (3.4, 3.6, 0.0, 9.0),
    (4.6, 4.8, 1.0, 10.0),
    (5.8, 6.0, 0.0, 6.0),
    (5.8, 6.0, 7.0, 10.0),
    (7.0, 7.2, 1.0, 10.0),
    (8.2, 8.4, 0.0, 8.5),
    (8.4, 9.3, 8.3, 8.5),
    (9.3, 10.0, 7.1, 7.3),
    (8.4, 9.3, 5.9, 6.1),
    (9.3, 10.0, 4.7, 4.9),
    (8.4, 9.3, 3.5, 3.7),
    (9.3, 10.0, 2.3, 2.5),
)
U_SET = ((-1.0, -1.0), (1.0, 1.0))
TARGET_SCOTS = ((9.0, 0.0), (9.51, 0.51))
TAU_REISSIG, TAU_AJELEYE, TAU_SCOTS = 0.3, 0.25, 0.3
LAMBDA_BAR = (0.15, 0.15, 0.015)
W_BAR_KAZEMI = (0.01, 0.0, 0.0)
_NAMES = {
    "state_names": ("x1", "x2", "x3"),
    "input_names": ("u1", "u2"),
    "disturbance_names": ("w1", "w2", "w3"),
}


def vector_field(x, u):
    """The bicycle vector field :math:`f(x, u)` of [reissig2017feedback], Sec. IX-A, for
    batches ``x`` (K, 3) and ``u`` (K, 2)."""
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    alpha = np.arctan(np.tan(u[:, 1]) / 2.0)
    speed = u[:, 0] / np.cos(alpha)
    return np.stack(
        [
            speed * np.cos(alpha + x[:, 2]),
            speed * np.sin(alpha + x[:, 2]),
            u[:, 0] * np.tan(u[:, 1]),
        ],
        axis=1,
    )


def dynamics(x, u, w):
    """:math:`f(x, u) + w` for batches (``w`` (K, 3); the additive disturbance of
    [ajeleye2023datadriven] eq. (17) and [kazemi2024datadriven] eq. (20))."""
    return vector_field(x, u) + np.asarray(w, dtype=float)


def flow(x, u, tau, w=None):
    """The exact solution at time ``tau`` of :math:`\\dot x = f(x, u)` with ``u`` constant
    (no disturbance), for batches ``x`` (K, 3) and one input ``u`` (2,) or a batch (K, 2).

    With :math:`\\omega = u_1 \\tan u_2` and :math:`s = u_1 / \\cos\\alpha`:
    :math:`x_3(t) = x_3 + \\omega t`, and for :math:`\\omega \\ne 0`
    :math:`x_1(t) = x_1 + (s/\\omega)(\\sin(\\alpha + x_3(t)) - \\sin(\\alpha + x_3))`,
    :math:`x_2(t) = x_2 - (s/\\omega)(\\cos(\\alpha + x_3(t)) - \\cos(\\alpha + x_3))`;
    for :math:`\\omega = 0` the motion is straight. With a disturbance ``w`` (K, 3) or (3,)
    held constant, :math:`\\dot x = f(x, u) + w`: :math:`\\omega` becomes
    :math:`\\omega + w_3` and :math:`w_1 t`, :math:`w_2 t` are added. Elementary integration
    of the source's vector field (no source needed); used by the reproduction and by the
    comparison harness's sampler of the maze entries.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    u = np.broadcast_to(np.asarray(u, dtype=float), (x.shape[0], 2))
    alpha = np.arctan(np.tan(u[:, 1]) / 2.0)
    s = u[:, 0] / np.cos(alpha)
    w = (
        np.zeros((x.shape[0], 3))
        if w is None
        else np.broadcast_to(np.asarray(w, float), (x.shape[0], 3))
    )
    omega = u[:, 0] * np.tan(u[:, 1]) + w[:, 2]
    th0 = alpha + x[:, 2]
    th1 = th0 + omega * tau
    straight = np.abs(omega) < 1e-12
    safe = np.where(straight, 1.0, omega)
    dx1 = np.where(straight, tau * s * np.cos(th0), s / safe * (np.sin(th1) - np.sin(th0)))
    dx2 = np.where(straight, tau * s * np.sin(th0), -s / safe * (np.cos(th1) - np.cos(th0)))
    return np.stack(
        [x[:, 0] + dx1 + tau * w[:, 0], x[:, 1] + dx2 + tau * w[:, 1], x[:, 2] + omega * tau],
        axis=1,
    )


def speed_bound(system, region=None) -> np.ndarray:
    """A bound :math:`v` on :math:`|\\dot x_j|` for every state, every input of the system's
    input box and every disturbance of its support (the region does not matter: the
    vector field depends on the state through :math:`\\cos`, :math:`\\sin` of
    :math:`x_3` only). With :math:`\\bar u_1 = \\max |u_1|`, :math:`\\bar u_2 = \\max |u_2|
    < \\pi/2` and :math:`\\bar w = \\max |w|`:
    :math:`v_{1,2} = \\bar u_1 / \\cos(\\arctan(\\tan(\\bar u_2)/2)) + \\bar w_{1,2}`,
    :math:`v_3 = \\bar u_1 \\tan \\bar u_2 + \\bar w_3` ([elementary]: :math:`|\\cos|,
    |\\sin| \\le 1`, and :math:`1/\\cos\\alpha` and :math:`\\tan u_2` grow with
    :math:`|u_2|`). On :math:`U = [-1, 1]^2`: :math:`(1.267, 1.267, 1.557)` plus the
    disturbance. Used for the speed margin between sampling instants (R-0065)."""
    U = system.input_space
    U = U if hasattr(U, "lo") else U.box_hull()
    u1 = float(np.max(np.abs([U.lo[0], U.hi[0]])))
    u2 = float(np.max(np.abs([U.lo[1], U.hi[1]])))
    if not u2 < np.pi / 2:
        return np.full(3, np.inf)
    d = system.disturbance
    w = getattr(d, "support", d)
    if w is None:
        # no disturbance at all, or one known only by its law (no bound): no finite speed
        if d is not None and getattr(d, "distribution", None) is not None:
            return np.full(3, np.inf)
        wb = np.zeros(3)
    else:
        w = w if hasattr(w, "lo") else w.box_hull()
        wb = np.maximum(np.abs(w.lo), np.abs(w.hi))
    s = u1 / np.cos(np.arctan(np.tan(u2) / 2.0))
    return np.array([s, s, u1 * np.tan(u2)]) + wb


def obstacles(x3_lo=-np.inf, x3_hi=np.inf) -> UnionSet:
    """The 15 obstacles as a union of boxes in :math:`\\mathbb{R}^3` (any orientation in
    ``[x3_lo, x3_hi]``)."""
    return UnionSet(Box([a, c, x3_lo], [b, d, x3_hi]) for a, b, c, d in OBSTACLES_2D)


def _target(lo2, hi2):
    return Box([lo2[0], lo2[1], -np.inf], [hi2[0], hi2[1], np.inf])


_OBSTACLE_NOTE = (
    "The obstacle coordinates are printed in none of the papers; they are those of the SCOTS "
    "vehicle example [rungger2015scotsvehicle] (15 boxes, removed from the state grid as outer "
    "approximations), checked by eye against the figure of each source."
)


def benchmark_patrol() -> Benchmark:
    """The patrolling problem of [reissig2017feedback], Sec. IX-A."""
    inf = np.inf
    X = Box([-inf, -inf, -inf], [inf, inf, inf])
    U = Box(*U_SET)
    X0 = FiniteSet([[0.4, 0.4, 0.0]])
    grid = Box([-0.1, -0.1, -np.pi], [10.1, 10.1, np.pi])
    return Benchmark(
        id="vehicle_patrol_reissig",
        catalogue_id="C2",
        title="Vehicle patrolling between two regions of a maze (feedback refinement relations)",
        system=ContinuousTimeSystem(
            dynamics,
            X,
            U,
            disturbance=Box([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            initial=X0,
            **_NAMES,
        ),
        sets={"X": X, "U": U, "X0": X0, "X_data": grid},
        spec=Specification(
            "ltl",
            {
                "avoid": obstacles(),
                "target1": _target((0.0, 0.0), (0.5, 0.5)),
                "target2": _target((9.0, 0.0), (9.5, 0.5)),
            },
            formula="G !avoid & G F target1 & G F target2",
            description="from (0.4, 0.4, 0), never touch an obstacle and visit [0, 0.5]^2 x R "
            "and [9, 9.5] x [0, 0.5] x R infinitely often (eq. (28))",
        ),
        tags={"nonlinear", "continuous_time", "path_planning", "periodic"},
        source=Source(
            "reissig2017feedback",
            "Section IX-A, eq. (28), Fig. 6",
            "obstacles from [rungger2015scotsvehicle]",
        ),
        setup={
            "tau": TAU_REISSIG,
            "X0_source": "Sec. IX-A, A_{1,0} = {(0.4, 0.4, 0)}",
            "periodic": {"x3": 2 * np.pi},
            "grid_centres": "(2/10)[0; 50] x (2/10)[0; 50] x (2 pi/35)[-17; 17]",
            "grid_radius": (0.1, 0.1, np.pi / 35),
            "overflow_cells": "{x_j >= 10.1}, {x_j <= -0.1}, j in {1, 2}",
            "inputs": "{0, +-0.3, +-0.6, +-0.9}^2 (49 inputs)",
            "growth_bound": "beta(r, u) = r + r3 L13(u) (tau, tau, 0), "
            "L13 = L23 = |u1 sqrt(tan(u2)^2/4 + 1)|, other entries 0 (Thm. VIII.5)",
            "obstacle_cells": "F2(x2, u) is empty when the cell x2 meets an obstacle",
            "synthesis": "nu Z. cap_i mu Y. (pre(Y) cup (A2,ri cap pre(Z))), pre(A) = cells "
            "with an input whose successors are nonempty and in A (GR(1) with two goals)",
        },
        reported={
            "transitions": 37266181,
            "abstraction_time_s": 2.25,
            "synthesis_time_s": 0.54,
            "transitions_sup_L": 43288873,
            "sup_L_solvable": False,
            "machine": "Intel Core i7 2.9 GHz",
        },
        status="verified",
        notes=(
            _OBSTACLE_NOTE,
            "The source's state set is R^3 (angle unbounded, f periodic in x3); X_data is the "
            "box covered by the source's compact cells, [-0.1, 10.1]^2 x [-pi, pi].",
            "With the growth bound sup_u L(u) the source's abstraction has 43288873 "
            "transitions and the control problem is unsolvable (Sec. IX-A, last paragraph).",
            "reproductions/tac2017_reissig.py recounts both transition counts with the source's "
            "convention (closed cells, touching cells meet; Def. VIII.3 eq. (24), Fig. 6): "
            "38879942 (+4.3 %) and 41670917 (-3.7 %). The gaps are not explained.",
            "reproductions/tac2017_reissig_patrol.py solves the patrol game (periodic angle, "
            "generalized Büchi fixed point): solvable with L(u) (65114 of 65345 safe cells "
            "winning, start won), unsolvable with sup_u L(u) (no winning cell), as reported.",
        ),
    )


def benchmark_ajeleye() -> Benchmark:
    """The reach-avoid problem of [ajeleye2023datadriven], Sec. IV."""
    x3 = np.pi + 0.3798
    X = Box([0.0, 0.0, -x3], [10.0, 10.0, x3])
    U = Box(*U_SET)
    X0 = FiniteSet([[0.0, 0.2, 0.0]])
    lam = np.asarray(LAMBDA_BAR)
    return Benchmark(
        id="vehicle_reach_ajeleye",
        catalogue_id="C2",
        title="Vehicle reaching a target through a maze, bounded disturbance (data-driven "
        "growth bounds)",
        system=ContinuousTimeSystem(
            dynamics, X, U, disturbance=Box(-lam, lam), initial=X0, **_NAMES
        ),
        sets={"X": X, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid",
            {"target": _target(*TARGET_SCOTS), "avoid": obstacles()},
            description="reach [9, 9.51] x [0, 0.51] (any orientation) avoiding the obstacles "
            "drawn in Fig. 2",
        ),
        tags={"nonlinear", "continuous_time", "path_planning", "bounded_noise"},
        source=Source(
            "ajeleye2023datadriven",
            "Section IV, eq. (17), Table I, Fig. 2",
            "model from [reissig2017feedback]; obstacles from [rungger2015scotsvehicle]",
        ),
        setup={
            "tau": TAU_AJELEYE,
            "eta_u": (0.3, 0.3),
            "eta_x_initial": (0.9, 0.9, 0.001),
            "eta_x_optimised": (0.0669, 0.0669, 0.1899),
            "lipschitz_estimated": {"L_x": 1.1697, "L_lambda": 1.21},
            "X0_source": "Fig. 2 caption, x0 = [0; 0.2; 0]",
            "data_law": "trajectories of the model, sampled per sub-grid cell (Alg. 1)",
        },
        reported={
            "controller_domain_states": 927916,
            "reduction_vs_naive_grid_percent": {
                "transitions": 54.3,
                "time": 59.2,
                "memory": 53.8,
            },
            "machine": "MacBook Pro, 64 GB RAM, 3.2 GHz",
        },
        status="partial",
        notes=(
            _OBSTACLE_NOTE,
            "Table I is an image; its absolute numbers are not copied here (see "
            "reproductions/lcss2023_ajeleye.py for the checks made on it).",
            "The source states X = [0, 10]^2 x [-pi - 0.3798, pi + 0.3798] (the SCOTS grid "
            "bound with eta = 0.2 gives pi + 0.4); the entry copies the source.",
        ),
    )


def benchmark_kazemi() -> Benchmark:
    """The path-planning problem of [kazemi2024datadriven], Sec. VI-B."""
    X = Box([0.0, 0.0, -np.pi - 0.4], [10.0, 10.0, np.pi + 0.4])
    U = Box(*U_SET)
    X0 = FiniteSet([[0.0, 1.2, 0.0]])
    w_bar = np.asarray(W_BAR_KAZEMI)
    return Benchmark(
        id="vehicle_reach_kazemi",
        catalogue_id="C2",
        title="Vehicle reaching a target through a maze, disturbance on x1 (scenario growth "
        "bounds)",
        system=ContinuousTimeSystem(
            dynamics, X, U, disturbance=Box(-w_bar, w_bar), initial=X0, **_NAMES
        ),
        sets={"X": X, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid",
            {"target": _target(*TARGET_SCOTS), "avoid": obstacles()},
            description="from (0, 1.2, 0) reach [9, 9.51] x [0, 0.51] avoiding the obstacles "
            "drawn in Figs. 3 and 4",
        ),
        tags={"nonlinear", "continuous_time", "path_planning", "bounded_noise"},
        source=Source(
            "kazemi2024datadriven",
            "Section VI-B, eq. (20), Table II, Figs. 3-4",
            "read in arXiv 2206.08069v1; obstacles from [rungger2015scotsvehicle]",
        ),
        setup={
            "tau": TAU_SCOTS,
            "w_bar_runs": ((0.0, 0.0, 0.0), (0.01, 0.0, 0.0)),
            "eta_u": (0.3, 0.3),
            "eta_x_start": (1.6, 1.6, 1.6),
            "refinement": "halve eta_x until a controller is found (five iterations)",
            "beta": 0.01,
            "epsilon": 0.01,
            "L_phi_estimated": 1.46,
            "X0_source": "Sec. VI-B, (x0, y0, theta0) = (0, 1.2, 0)",
        },
        reported={
            "n_x": 88500,
            "n_u": 24,
            "samples_N": {"w_bar_0": 3127, "w_bar_0.01": 4277},
            "time_min": {"w_bar_0": 225, "w_bar_0.01": 513},
            "winning_states": {"w_bar_0": 405493, "w_bar_0.01": 447212},
        },
        status="partial",
        notes=(
            _OBSTACLE_NOTE,
            "The source does not state the sampling period; the entry uses tau = 0.3 of the "
            "SCOTS example it compares with (an assumption).",
            "The source runs w_bar = (0, 0, 0) and (0.01, 0, 0); the entry holds the second, "
            "the disturbance being w1 in [-0.01, 0.01] on dx1/dt only.",
            "Sec. VI-B reports n_u = 24, while eta_u = 0.3 on [-1, 1]^2 gives 7 x 7 = 49 grid "
            "inputs, and winning regions |V| larger than n_x = 88500 (the refinement changes "
            "the grid); all copied as printed.",
        ),
    )


#: the small course of ``vehicle_reach_course`` (made by ddma, not from a paper)
COURSE_X = ((0.0, 0.0, -2.0), (3.0, 3.0, 2.0))
COURSE_OBSTACLE = (1.2, 1.8, 0.0, 1.8)
COURSE_TARGET = ((2.2, 0.2), (2.8, 0.8))
COURSE_START = (0.5, 0.5, 0.0)
COURSE_INPUTS = (-0.9, -0.45, 0.0, 0.45, 0.9)


def benchmark_course() -> Benchmark:
    """A small reach-avoid course for the same vehicle (made by ddma, not from a paper)."""
    X = Box(*COURSE_X)
    U = Box(*U_SET)
    X0 = FiniteSet([list(COURSE_START)])
    w_bar = np.asarray(W_BAR_KAZEMI)
    a, b, c, d = COURSE_OBSTACLE
    avoid = UnionSet([Box([a, c, -np.inf], [b, d, np.inf])])
    return Benchmark(
        id="vehicle_reach_course",
        catalogue_id="C2",
        title="Vehicle reaching a target around one obstacle, disturbance on x1 (small course "
        "made by ddma)",
        system=ContinuousTimeSystem(
            dynamics, X, U, disturbance=Box(-w_bar, w_bar), initial=X0, **_NAMES
        ),
        sets={"X": X, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid",
            {"target": _target(*COURSE_TARGET), "avoid": avoid},
            description="from (0.5, 0.5, 0) reach [2.2, 2.8] x [0.2, 0.8] (any orientation) "
            "avoiding [1.2, 1.8] x [0, 1.8]",
        ),
        tags={"nonlinear", "continuous_time", "path_planning", "bounded_noise", "ddma_made"},
        source=Source(
            "reissig2017feedback",
            "Section IX-A (vehicle model only; unnumbered vector field)",
            "course made by ddma (not from a paper); disturbance as [kazemi2024datadriven], "
            "eq. (20)",
        ),
        setup={
            "tau": TAU_SCOTS,
            "inputs": "{0, +-0.45, +-0.9}^2 (25 inputs)",
            "X0_source": "made by ddma: x0 = (0.5, 0.5, 0)",
            "made_by": "ddma (2026-12-07), for head-to-head runs of the growth-bound methods",
        },
        reported={},
        status="verified",
        notes=(
            "Made by ddma, not from a paper: a course small enough that every growth-bound "
            "method (Ajeleye et al. 2023, Kazemi et al. 2024, the bounded-derivative models of "
            "TAC 2024 / the thesis) runs on the same grid in minutes. The vehicle is that of "
            "[reissig2017feedback], the disturbance that of [kazemi2024datadriven].",
            "The model-based reference (ddma.symbolic.flow_bound) wins the start with a "
            "25 x 25 x 21 grid with cell centres on the bounds of X (also 28 x 28 x 17), "
            "not with 25 x 25 x 17 (ddma's check, 2026-12-07).",
        ),
    )


def _register_speed_bound():
    from ..core.guarantee.intersample import register_speed_bound

    register_speed_bound(dynamics, speed_bound)


_register_speed_bound()
