"""A5 ``acc_force_ifac``: cruise control with force inputs, Euler step 0.8 s.

Source: [makdesi2026synthesis], Section 6, eqs. (14) to (17), parameters from
[ivanova2022lazy]. Both vehicles follow :math:`m \\dot\\nu = \\alpha(F, \\nu) = F - (f_0 + f_1
\\nu + f_2 \\nu^2)` (14). The follower (15) has
:math:`m \\dot v_f = \\alpha(u, v_f)` for :math:`v_f > 0` and :math:`\\max(\\alpha(u, 0), 0)` at
:math:`v_f = 0`; the leader (16), driven by the force :math:`w`, saturates at :math:`0` and
:math:`v_{max}`; the distance follows :math:`\\dot d = v_l - v_f` (17). The paper works in the
coordinates :math:`x = (z, h, v_f)` with :math:`z = -v_l`, :math:`h = -d`, in which the system
is monotone:

.. math::

    \\dot z = -\\dot v_l, \\qquad \\dot h = v_f - v_l = v_f + z,

with :math:`\\dot v_f` as in (15), discretised by Euler with :math:`\\tau = 0.8` s.
Parameters: :math:`m = 1370` kg,
:math:`f_0 = 51.0709` N, :math:`f_1 = 0.3494` N s/m, :math:`f_2 = 0.4161` N s²/m²,
:math:`u, w \\in [-0.3 m g, 0.2 m g]`, :math:`g = 9.81` m/s², :math:`v_{max} = 30` m/s.
Specification: safety of the lower-closed set :math:`v_f \\le 30`, :math:`h \\le -10`.
No reproduction script yet.

Known issue with the published result (found by the author, 2026-12-06): Section 6.1 states
that the leader's force acts as a disturbance in :math:`[F_{min}, F_{max}]` and that the
61 skyline points of Fig. 1 give a robust safe region. The run behind Fig. 1 drew one leader
force per data point and gave the method (whose disturbance is additive, in state units)
the placeholder bounds :math:`W = [-0.01, 0.01]` in every state coordinate. The leader's
effect, :math:`\\tau |\\alpha(F_{min}, v_l)| / m \\approx 2.4` to :math:`2.6` m/s per step on
:math:`z` in this entry, is not in that margin. What the run certifies is invariance for
the sampled leader behaviour plus a :math:`\\pm 0.01` margin, not robustness over
:math:`[F_{min}, F_{max}]`. With the leader braking hard (:math:`w = F_{min}`) no lower set
:math:`\\{x \\le T\\}` of this specification with a moving car is robustly invariant: if
:math:`v_l > 0` at the corner, :math:`z` grows for every input; if :math:`v_l = 0` and
:math:`v_f > 0`, :math:`h` grows (an elementary argument made in ddma from eqs. (14) to (17),
not from a published source; checked in ``tests/test_benchmarks.py``). The entry keeps the
leader force as the disturbance over :math:`[F_{min}, F_{max}]`, so a method run on it must
be robust to that range; ``reported`` holds the published numbers and, under
``certified_disturbance``, what they actually certify.
"""

import numpy as np

from ..core.statespace import DiscreteTimeSystem
from ..core.timedomain import DiscreteTime
from ._record import Benchmark, Box, Source, Specification

M, F0, F1, F2, G = 1370.0, 51.0709, 0.3494, 0.4161, 9.81
F_MIN, F_MAX = -0.3 * M * G, 0.2 * M * G
V_MAX, TAU = 30.0, 0.8
X_LO, X_HI = np.array([-30.0, -50.0, 0.0]), np.array([0.0, -10.0, 30.0])


def alpha(F, v):
    """Force balance :math:`\\alpha(F, \\nu)` of eq. (14)."""
    return F - (F0 + F1 * v + F2 * v**2)


def follower(u, vf):
    """:math:`m \\dot v_f` of eq. (15) (the ``v_f = 0`` branch for ``v_f <= 0``)."""
    return np.where(vf > 0, alpha(u, vf), np.maximum(alpha(u, 0.0), 0.0))


def leader(w, vl):
    """:math:`m \\dot v_l` of eq. (16), read with ``a = w`` (branches at the bounds for
    ``v_l <= 0`` and ``v_l >= v_max``)."""
    at_zero = np.maximum(alpha(w, 0.0), 0.0)
    at_max = np.minimum(alpha(w, V_MAX), 0.0)
    return np.where(vl <= 0, at_zero, np.where(vl >= V_MAX, at_max, alpha(w, vl)))


def dynamics(x, u, w):
    """Euler step of eqs. (15) to (17) in the coordinates (z, h, v_f), with the velocities
    clipped to their ranges, for batches ``x`` (K, 3), ``u`` (K, 1), ``w`` (K, 1)."""
    z, h, vf = x.T
    vl = -z
    rate = np.stack([-leader(w[:, 0], vl) / M, vf - vl, follower(u[:, 0], vf) / M], axis=1)
    out = x + TAU * rate
    # keep the velocities in their ranges, as the saturations of (15), (16) do in continuous
    # time: v_f >= 0, 0 <= v_l <= v_max (z = -v_l in [-v_max, 0])
    out[:, 0] = np.clip(out[:, 0], -V_MAX, 0.0)
    out[:, 2] = np.maximum(out[:, 2], 0.0)
    return out


def benchmark() -> Benchmark:
    """The cruise-control benchmark of [makdesi2026synthesis]."""
    inf = np.inf
    X = Box(X_LO, X_HI)
    U = Box([F_MIN], [F_MAX])
    return Benchmark(
        id="acc_force_ifac",
        catalogue_id="A5",
        title="Cruise control with force inputs (monotone coordinates)",
        system=DiscreteTimeSystem(
            dynamics,
            X,
            U,
            disturbance=Box([F_MIN], [F_MAX]),
            time=DiscreteTime(period=TAU),
            state_names=("z", "h", "v_f"),
            input_names=("u",),
            disturbance_names=("w",),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification(
            "safety",
            {"safe": Box([-inf, -inf, -inf], [inf, -10.0, 30.0])},
            description="v_f <= 30 m/s and d >= 10 m, i.e. h <= -10 (lower closed)",
        ),
        tags={"monotone", "nonlinear", "polynomial", "bounded_noise", "euler"},
        source=Source(
            "makdesi2026synthesis",
            "Section 6, eqs. (14) to (17)",
            "parameters from [ivanova2022lazy]",
        ),
        setup={
            "data_law": "uniform",
            "n_data": 1000,
            "data_domain": "z in [-30, 0], h in [-50, -10], v_f in [0, 30]; u, w uniform",
            "parameters": {
                "m": M,
                "f0": F0,
                "f1": F1,
                "f2": F2,
                "g": G,
                "v_max": V_MAX,
                "tau": TAU,
            },
        },
        reported={
            "valid_intersections": 2334263,
            "skyline_points": 61,
            "time_intersections_s": 80.0,
            "time_skyline_s": 30.0,
            "max_safe_input_range_N": [-3500.0, 0.0],
            "certified_disturbance": (
                "one leader force per data point, uniform in [F_min, F_max], plus additive "
                "W = [-0.01, 0.01] in every state coordinate (placeholder); not robust over "
                "[F_min, F_max]"
            ),
        },
        status="partial",
        notes=(
            "Erratum (published result): Sec. 6.1 claims a safe region robust to every "
            "leader force in [F_min, F_max], but the run behind Fig. 1 used W = [-0.01, 0.01] "
            "per state coordinate as a placeholder and one sampled leader force per data "
            "point. The 61 skyline points certify invariance for the sampled leader "
            "behaviour plus a +-0.01 margin only. Under hard braking (w = F_min) no lower set "
            "of this specification with a moving car is robustly invariant (see the module "
            "docstring). The author is deciding between a corrigendum and another example.",
            "Eq. (16) writes the leader's force as a in the saturated branches and w in the "
            "free one; the entry reads a = w.",
            "The source gives the saturations at v = 0 and v = v_max of the vector field, "
            "not how the Euler step treats velocities that cross them. The entry clips the "
            "stepped velocities to v_f >= 0 and 0 <= v_l <= v_max; with the clipping the step "
            "is continuous at the bounds and nondecreasing in (z, h, v_f) and u (without it, "
            "a follower slightly above 0 would go backwards and the step would not be "
            "monotone).",
            "The paper states no state set beyond the data domain; X is set to the data domain.",
            "The reported times and the input range (about 0 to -3500 N) are approximate "
            "values from the text. w acts in reverse order: z is nonincreasing in w.",
        ),
    )
