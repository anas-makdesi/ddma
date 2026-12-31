"""A4 ``vehicle_ct_saoud`` and ``vehicle3d_ct_saoud``: continuous-time vehicle following.

Source: Saoud, Makdesi, Maghenem, Girard, Arcak [saoud2026complete], Section VI, eqs. (29) to (31),
Table I. Follower dynamics, eq. (29):

.. math::

    m \\dot v = \\beta(u, v) = \\begin{cases} u - f_0 - f_2 v^2 & v > 0, \\\\
    \\max(u - f_0, 0) & v = 0, \\end{cases}

with :math:`m = 1370` kg, :math:`f_0 = 51.0709` N, :math:`f_2 = 0.4161` N s²/m²,
:math:`u \\in [-4031.9, 2687.9]`, :math:`v_{max} = 15` m/s (Table I).

- 2D, eq. (30): :math:`\\dot h = d - v`, :math:`m \\dot v = \\beta(u, v)`; the leader velocity
  :math:`d \\in [0, v_{max}]` is the disturbance in the text; the author's code behind
  Sec. VI fixes :math:`d = 5` m/s (erratum; with the printed range no cell-based abstraction
  certifies any state). The entry takes :math:`d \\in [5, v_{max}]`. Specification: safety
  :math:`((0, +\\infty) \\times [0, v_{max}])`, lower closed for the order
  :math:`y \\le_2 x \\iff y_1 \\ge x_1, y_2 \\le x_2`; the entry counts every
  :math:`h > 70` m as safe.
- 3D, eq. (31): :math:`\\dot h = v_2 - v_1`, :math:`m \\dot v_1 = \\beta(u, v_1)`,
  :math:`m \\dot v_2 = \\gamma(d, v_2)`, with :math:`\\gamma` the leader's version of
  :math:`\\beta` saturated at :math:`0` and :math:`v_{max}`; the leader force
  :math:`d \\in [u_{min}, u_{max}]` is the disturbance.

The source samples both with :math:`\\tau = 0.5` s but does not say how; the entries give the
vector field (a :class:`~ddma.core.ContinuousTimeSystem`, with ``setup["tau"] = 0.5``).
:func:`discretize_2d` and :func:`discretize_3d` give ddma's sampled model (explicit Euler
steps projected onto the velocity bounds), which the comparison harness uses for these
entries. No reproduction script yet.
"""

import numpy as np

from ..core.system.statespace import ContinuousTimeSystem, DiscreteTimeSystem
from ..core.system.timedomain import DiscreteTime
from ._record import Benchmark, Box, Source, Specification

M, F0, F2 = 1370.0, 51.0709, 0.4161
U_MIN, U_MAX = -4031.9, 2687.9
V_MAX, H_MAX, TAU = 15.0, 70.0, 0.5
#: leader velocity range of the entry (m/s): lower end of the source's runs; see
#: :data:`_ERRATUM_RUN`
D_LO, D_HI = 5.0, V_MAX

_ERRATUM_RUN = (
    "Erratum (the author's code, read 2026-12-07): the runs behind Sec. VI fix the leader "
    "velocity at d = 5 m/s, with no disturbance range, while the text has d in [0, v_max]. "
    "MATLAB Matlab/Old/arcak_basis_modified.m (assume=[0 -5], grid 280 x 60, 10 inputs, "
    "tau = 0.9 s) and Python Complete_abstractions_monotone/code/systems.py with main.py "
    "(disturbance_bounds [[-5, -5]], tau = 0.5 s, RK4, 70 x 20 grid). Both treat leaving "
    "through h = 70 as safe. With d in [0, v_max] the leader may stop, and no cell-based "
    "abstraction certifies any state (the lowest winning cell always has a successor below "
    "it). The entry takes d in [5, v_max] = [5, 15] m/s with tau = 0.5 s (maintainer's "
    "decision 2026-12-07): a real disturbance whose slowest leader is the code's 5 m/s. A "
    "faster leader only increases h, which is never worse in the order <=_2, so the true "
    "winning set is the one of the code's run (elementary: the model is monotone in d). "
    "The reported numbers come from the code's 5 m/s runs."
)

_NOTES_COMMON = (
    "The state set X = [0, 70] x [0, 15] is not printed as a set. It is read from the "
    "source: v in [0, v_max] with v_max = 15 m/s (Table I, Sec. VI-A), h up to d' = 70 m "
    "(Table I), the h axes of Figs. 4 to 10 (0 to 70 m), the 280 x 60 grid for "
    "eta = (0.25, 0.25) (70 / 0.25 = 280; 15 / 0.25 = 60), and the extended state space of "
    "volume 1092.75 = 70.5 x 15.5 (that is, X enlarged by xi = 0.5) in Sec. VI-E.",
    "Table I also lists d1 = 10 m. The paper takes Table I from [saoud2021contract] and uses "
    "no d1 = 10 m anywhere: its safety specification is h > 0 (Sec. VI-A), and the symbol "
    "d1 in the text is the lower bound of the leader velocity set D = [d1, d2] = [0, v_max] "
    "(2D case) or of the leader force set D = [U_min, U_max] (3D case), not 10 m. The entry "
    "follows the text and does not use d1 = 10 m.",
    "The source does not say how the discrete-time model with tau = 0.5 s is obtained; the "
    "entry gives the vector field.",
    "Eq. (29) defines the follower only for v >= 0; the entry uses the v = 0 branch for v <= 0.",
    "Sampled model (discretize_2d, discretize_3d): the source does not say how it samples. "
    "Classical Runge-Kutta steps are not usable here: the right-hand side jumps at v = 0 "
    "(braking with u < f0 gives u - f0 < 0 for v > 0 and 0 at v = 0), and RK4 steps across "
    "the jump give negative velocities and successors that are not Lipschitz in v (checked "
    "on random pairs, slopes above 1000). ddma uses explicit Euler steps with each velocity "
    "projected onto its bounds after every step (v >= 0; the leader's v2 also <= v_max), "
    "which is the v = 0 branch of eq. (29) (new modelling choice, not in the source).",
)


def beta(u, v):
    """Follower force balance :math:`\\beta(u, v)` of eq. (29) (the ``v = 0`` branch for
    ``v <= 0``)."""
    return np.where(v > 0, u - F0 - F2 * v**2, np.maximum(u - F0, 0.0))


def gamma(d, v):
    """Leader force balance :math:`\\gamma(d, v)` of Section VI-C, saturated at 0 and v_max."""
    inner = d - F0 - F2 * v**2
    at_zero = np.maximum(d - F0, 0.0)
    at_max = np.minimum(d - F0 - F2 * V_MAX**2, 0.0)
    return np.where(v <= 0, at_zero, np.where(v >= V_MAX, at_max, inner))


def dynamics_2d(x, u, w):
    """Vector field of eq. (30) for batches ``x`` (K, 2) = (h, v), ``u`` (K, 1),
    ``w`` (K, 1) = d."""
    h_dot = w[:, 0] - x[:, 1]
    return np.stack([h_dot, beta(u[:, 0], x[:, 1]) / M], axis=1)


def dynamics_3d(x, u, w):
    """Vector field of eq. (31), with beta(u, v1) and gamma(d, v2) (the printed equation
    swaps v1 and v2; see the entry's notes), for batches
    ``x`` (K, 3) = (h, v1, v2), ``u`` (K, 1), ``w`` (K, 1) = d."""
    h, v1, v2 = x.T
    return np.stack([v2 - v1, beta(u[:, 0], v1) / M, gamma(w[:, 0], v2) / M], axis=1)


#: Euler steps per sampling period of :func:`discretize_2d` and :func:`discretize_3d`.
SUBSTEPS = 100


def _euler_2d(x, u, w, tau, substeps):
    h, v = x[:, 0].copy(), x[:, 1].copy()
    a, d, dt = u[:, 0], w[:, 0], tau / substeps
    for _ in range(substeps):
        h = h + dt * (d - v)
        v = np.maximum(v + dt * beta(a, v) / M, 0.0)
    return np.stack([h, v], axis=1)


def _euler_3d(x, u, w, tau, substeps):
    h, v1, v2 = (x[:, i].copy() for i in range(3))
    a, d, dt = u[:, 0], w[:, 0], tau / substeps
    for _ in range(substeps):
        h = h + dt * (v2 - v1)
        v1n = np.maximum(v1 + dt * beta(a, v1) / M, 0.0)
        v2 = np.clip(v2 + dt * gamma(d, v2) / M, 0.0, V_MAX)
        v1 = v1n
    return np.stack([h, v1, v2], axis=1)


def _sampled(system, step, tau):
    return DiscreteTimeSystem(
        step,
        system.state_space,
        system.input_space,
        disturbance=system.disturbance,
        n_w=system.n_w,
        output_space=system.output_space,
        initial=system.initial,
        measurement_noise=system.measurement_noise,
        output_map=system.output_map,
        time=DiscreteTime(period=tau),
        name=system.name,
        state_names=system.state_names,
        input_names=system.input_names,
        disturbance_names=system.disturbance_names,
    )


def discretize_2d(system, tau: float = TAU, substeps: int = SUBSTEPS) -> DiscreteTimeSystem:
    """ddma's sampled model of eq. (30): ``substeps`` explicit Euler steps over ``tau`` with
    the input and the leader velocity held constant, the velocity projected onto
    :math:`v \\ge 0` after each step (the ``v = 0`` branch of eq. (29)).

    Properties used by the comparison harness [elementary, from the step]: each velocity
    step :math:`v \\mapsto \\max(v + \\delta (u - f_0 - f_2 v^2)/m, 0)` has slope in
    :math:`[0, 1]` in v (for :math:`v < m / (2 \\delta f_2)`, about 3e5 m/s here) and in
    :math:`[0, \\delta / m]` in u, and h gains :math:`\\delta (d - v)` per step. So the
    sampled map is increasing in h, v, u for v and decreasing in v, u for h, the leader
    velocity enters as :math:`+ \\tau d` in h, and the map is Lipschitz in the infinity norm
    with constant :math:`1 + \\tau` in the state and :math:`\\tau` in d. A leader velocity that
    varies within the period adds its mean times :math:`\\tau`, so holding d constant loses
    no successor. New modelling choice (the source does not say how it samples).
    """
    tau, substeps = float(tau), int(substeps)

    def step(x, u, w):
        return _euler_2d(np.atleast_2d(x), np.atleast_2d(u), np.atleast_2d(w), tau, substeps)

    return _sampled(system, step, tau)


def discretize_3d(system, tau: float = TAU, substeps: int = SUBSTEPS) -> DiscreteTimeSystem:
    """ddma's sampled model of eq. (31): as :func:`discretize_2d`, with the leader velocity
    :math:`v_2` projected onto :math:`[0, v_{max}]` (the saturation of :math:`\\gamma`) and
    the leader force d held constant over the period (new modelling choice)."""
    tau, substeps = float(tau), int(substeps)

    def step(x, u, w):
        return _euler_3d(np.atleast_2d(x), np.atleast_2d(u), np.atleast_2d(w), tau, substeps)

    return _sampled(system, step, tau)


def _source():
    return Source(
        "saoud2026complete",
        "Section VI, eqs. (29) to (31), Table I",
        "model adapted from [saoud2021contract]",
    )


def _parameters():
    return {"M": M, "f0": F0, "f2": F2, "v_max": V_MAX, "tau": TAU}


def benchmark_2d() -> Benchmark:
    """The 2D vehicle-following benchmark, eq. (30), with leader velocity in [5, 15] m/s.

    The leader velocity ranges over :math:`[5, v_{max}]` m/s: the text has
    :math:`[0, v_{max}]`, with which no cell-based abstraction certifies any state, and the
    author's code behind Sec. VI fixes :math:`d = 5` m/s (erratum in the notes; maintainer's
    decision 2026-12-07).

    Encoded lower closed for the order :math:`\\le_2` of the source (Sec. VI-A), as its
    safety specification is: the state set and the safe set are
    :math:`X = S = [0, +\\infty) \\times (-\\infty, v_{max}]` (only :math:`h \\ge 0` and
    :math:`v \\le v_{max}` are constraints; distances above 70 m are safe, maintainer's
    decision 2026-12-07), and the source's grid domain :math:`[0, 70] \\times [0, 15]` is
    the data domain and evaluation box (``sets["X_data"]``, ``sets["X_eval"]``).
    """
    inf = np.inf
    X = Box([0.0, -inf], [inf, V_MAX])
    G = Box([0.0, 0.0], [H_MAX, V_MAX])
    U = Box([U_MIN], [U_MAX])
    D = Box([D_LO], [D_HI])
    reported = {
        "epsilon_20x14": [7.0, 7.0],
        "safe_cells_model_based_70x20": 1172,
        "safe_cells_data_driven_70x20": 1200,
        "xi": [0.5, 0.5],
        "p_s": 2.2878e-5,
        "beta": 0.1,
        "N_required": 517939,
        "monte_carlo_success": [918, 1000],
    }
    return Benchmark(
        id="vehicle_ct_saoud",
        catalogue_id="A4",
        title="Continuous-time vehicle following, leader velocity in [5, 15] m/s",
        system=ContinuousTimeSystem(
            dynamics_2d,
            X,
            U,
            disturbance=D,
            state_names=("h", "v"),
            input_names=("u",),
            disturbance_names=("d",),
        ),
        sets={"X": X, "U": U, "X_data": G, "X_eval": G},
        spec=Specification(
            "safety",
            {"safe": Box([0.0, -inf], [inf, V_MAX])},
            description="h >= 0 and v <= v_max (h > 0, open, in the source), "
            "with any h above 70 m safe (maintainer's decision 2026-12-07; the source's "
            "specification is h > 0 only). The source states the specification as "
            "(0, +inf) x [0, v_max] and calls it lower closed for the order y <=_2 x iff "
            "y1 >= x1, y2 <= x2 because the model keeps v >= 0; the entry drops the bound "
            "v >= 0 so that the set is lower closed as a set in R^2. Both are the same for "
            "every trajectory that starts with v >= 0, since the model (and ddma's sampled "
            "model) never leaves v >= 0",
        ),
        tags={"monotone", "nonlinear", "bounded_noise", "continuous_time"},
        source=_source(),
        setup={
            "tau": TAU,
            "grids": ["20 x 14 states, 10 inputs", "280 x 60 states, 10 inputs (eta = 0.25)"],
            "data_driven": "70 x 20 states, 10 inputs, 1e4 samples at the maximal disturbance",
            "order": "y <=_2 x iff y1 >= x1 and y2 <= x2",
            "grid_domain": "[0, 70] x [0, 15] (sets['X_data']): the source's grids cover it",
            "parameters": _parameters(),
        },
        reported=reported,
        status="partial",
        notes=_NOTES_COMMON
        + (
            "In this 2D entry the box [0, 70] x [0, 15] above is the data domain and "
            "evaluation box (sets['X_data'], sets['X_eval']), and X is the lower-closed set "
            "[0, +inf) x (-inf, 15], as the specification (maintainer's decision "
            "2026-12-07: distances above 70 m count as safe). Grid methods in the comparison "
            "harness grid the data domain and treat leaving it through h = 70 (or v = 0) as "
            "safe, by the order of the source (new, unproven, R-0025).",
            "The paper prints N >= 517 939 for (27); with M = 14000, beta = 0.1 and the "
            "exact p_s = 0.25/10927.5, (27) gives N >= 517 932 (517 933 with the rounded p_s). "
            "The printed value is copied.",
            _ERRATUM_RUN,
        ),
    )


def benchmark_3d() -> Benchmark:
    """The 3D vehicle-following benchmark, eq. (31)."""
    inf = np.inf
    X = Box([0.0, 0.0, 0.0], [H_MAX, V_MAX, V_MAX])
    U = Box([U_MIN], [U_MAX])
    return Benchmark(
        id="vehicle3d_ct_saoud",
        catalogue_id="A4",
        title="Continuous-time vehicle following, leader force as disturbance",
        system=ContinuousTimeSystem(
            dynamics_3d,
            X,
            U,
            disturbance=Box([U_MIN], [U_MAX]),
            state_names=("h", "v1", "v2"),
            input_names=("u",),
            disturbance_names=("d",),
        ),
        sets={"X": X, "U": U},
        spec=Specification(
            "safety",
            {"safe": Box([0.0, 0.0, 0.0], [inf, V_MAX, V_MAX])},
            description="h > 0 and v1 in [0, v_max], with v2 in [0, v_max] (as for eq. (30))",
        ),
        tags={"monotone", "nonlinear", "bounded_noise", "continuous_time"},
        source=_source(),
        setup={"tau": TAU, "grid": "20 x 14 x 14 states, 10 inputs", "parameters": _parameters()},
        status="partial",
        notes=(
            "Erratum: eq. (31) prints m v1' = beta(u, v2) and m v2' = gamma(d, v1), with the "
            "velocities swapped. The text right after it calls v1 the follower velocity, with "
            "beta from (29), and v2 the leader velocity, and it defines gamma on v2 "
            "(d - f0 - f2 v2^2 for 0 < v2 < v_max); the entry uses beta(u, v1) and "
            "gamma(d, v2).",
            "The source does not print the 3D order or the h range; the entry reuses those "
            "of the 2D case.",
            "The source calls d the leader's acceleration, with d in [U_min, U_max] and "
            "m v2' = gamma(d, v2); the entry calls it the leader force, as its units are.",
        )
        + _NOTES_COMMON,
    )
