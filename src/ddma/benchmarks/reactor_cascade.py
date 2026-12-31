"""``reactor_cascade_1``: a stirred tank in which A and B react to a product and a side product;
:func:`cascade` gives the same model with any number of tanks in a row.

Source: Heinlein, Subramanian and Lucia [heinlein2025robust], Sec. V, unnumbered equations. The
volume :math:`V_R = 15` is shared by :math:`n_R` tanks, and what leaves tank :math:`i - 1` enters
tank :math:`i` (:math:`q = \\dot V_{out} n_R / V_R`). Per tank the state holds the concentrations of
A, B, the product R and the side product S and the temperature, and

.. math::

    \\dot c_A &= q (c_A^{in} - c_A) - r_1 - 2 r_2 + u_A / V, \\qquad
    \\dot c_B = q (c_B^{in} - c_B) - r_1 + u_B / V, \\\\
    \\dot c_R &= q (c_R^{in} - c_R) + r_1, \\qquad
    \\dot c_S = q (c_S^{in} - c_S) + r_2, \\\\
    \\dot T &= q (T^{in} - T) - r_1 \\Delta H_1 / (\\rho c_p) - r_2 \\Delta H_2 / (\\rho c_p)
              + k_A (T_J - T) / (\\rho c_p V),

    r_1 &= k_1 e^{-E_1 / (R (T + 273.15))} c_A c_B, \\qquad
    r_2 = k_2 e^{-E_2 / (R (T + 273.15))} c_A^2.

The inputs are the feeds :math:`u_A, u_B` (at most 1.5 mol/h over all tanks) and the temperature
:math:`T_J` of the jacket. The disturbance :math:`(k_1, k_2, \\Delta H_1, \\Delta H_2)` of each tank
is only known to 30 %, and may change at any time. The task: temperatures from 20 to 80 degrees and
:math:`c_S \\le 0.12`. More heat makes the reactions faster, which gives more heat.

States, inputs and disturbances are ordered by kind: all :math:`c_A` first, then all :math:`c_B`.
The numbers are not printed in the paper; they come from the script it names
(github.com/MoritzHein/RobMPCExploitMon). The upper limit 4 of the concentrations is also from
there.
"""

import numpy as np

from ..core.geometry.polytope import Polytope
from ..core.system.statespace import ContinuousTimeSystem
from ._record import Benchmark, Box, Source, Specification

VOLUME, FLOW = 15.0, 1.0
GAS = 8.3145
E1, E2 = 500.0, 600.0
HEAT = 0.5  # rho c_p
JACKET = 2.0  # k_A
T_IN = 60.0
K1, K2, DH1, DH2 = 2.0, 2.0, -100.0, -50.0
SPREAD = 0.3
FEED = 1.5
SIDE = 0.12
TAU = 1.0
START = 1e-4


def _split(a, kinds: int) -> list:
    """Rows as ``out[kind][tank]``, each a column."""
    tanks = a.shape[1] // kinds
    return [[a[:, j * tanks + i] for i in range(tanks)] for j in range(kinds)]


def field(x, u, w):
    """The vector field, on rows of ``(cA, cB, cR, cS, T)``, ``(uA, uB, TJ)`` and
    ``(k1, k2, dH1, dH2)``, each of them for all tanks."""
    return decomposition(x, w, x, w, u)


def decomposition(x, w, xh, wh, u):
    """The decomposition function of the vector field, as printed in the supplementary material of
    [heinlein2025robust], eq. (1): increasing in ``x``, ``w``, decreasing in ``xh``, ``wh`` (each
    coordinate free in its own state) for concentrations of at least 0 and ``dH < 0``. On the
    diagonal it is the field."""
    a, b, r, s, t = _split(x, 5)
    ah, bh, _, _, th = _split(xh, 5)
    k1, k2, _, _ = _split(w, 4)
    k1h, k2h, h1h, h2h = _split(wh, 4)
    ua, ub, tj = _split(u, 3)
    n = len(a)
    V = VOLUME / n
    q = FLOW / V

    def fast(energy, temperature):
        return np.exp(-energy / (GAS * (temperature + 273.15)))

    def mix(c, i, inlet=0.0):
        return q * ((c[i - 1] if i else inlet) - c[i])

    out = [[], [], [], [], []]
    for i in range(n):
        make = k1[i] * fast(E1, t[i]) * a[i] * b[i]
        side = k2[i] * fast(E2, t[i]) * a[i] ** 2
        slow = k1h[i] * fast(E1, th[i])
        out[0].append(
            mix(a, i) - slow * a[i] * bh[i] - 2 * k2h[i] * fast(E2, th[i]) * a[i] ** 2 + ua[i] / V
        )
        out[1].append(mix(b, i) - slow * ah[i] * b[i] + ub[i] / V)
        out[2].append(mix(r, i) + make)
        out[3].append(mix(s, i) + side)
        out[4].append(
            mix(t, i, T_IN)
            - (h1h[i] * make + h2h[i] * side) / HEAT
            + JACKET / (HEAT * V) * (tj[i] - t[i])
        )
    return np.stack([c for kind in out for c in kind], axis=1)


def cascade(tanks: int = 1) -> ContinuousTimeSystem:
    """The system with ``tanks`` tanks: 5 states, 3 inputs and 4 disturbances per tank."""
    n = int(tanks)
    if n < 1:
        raise ValueError("at least one tank")
    limits = Box(
        np.r_[np.zeros(4 * n), np.full(n, 20.0)],
        np.r_[np.full(3 * n, 4.0), np.full(n, SIDE), np.full(n, 80.0)],
    )
    u_lo = np.r_[np.zeros(2 * n), np.full(n, 20.0)]
    u_hi = np.r_[np.full(2 * n, FEED), np.full(n, 80.0)]
    inputs = Box(u_lo, u_hi)
    if n > 1:  # both feeds are shared
        shared = np.kron(np.eye(2, 3), np.ones(n))
        inputs = Polytope(
            np.vstack([np.eye(3 * n), -np.eye(3 * n), shared]), np.r_[u_hi, -u_lo, FEED, FEED]
        )
    p = np.repeat([K1, K2, DH1, DH2], n)
    wide = SPREAD * np.abs(p)
    return ContinuousTimeSystem(
        field, limits, inputs, disturbance=Box(p - wide, p + wide), n_w=4 * n,
        state_names=tuple(f"{c}_{i}" for c in ("cA", "cB", "cR", "cS", "T") for i in _count(n)),
        input_names=tuple(f"{c}_{i}" for c in ("uA", "uB", "TJ") for i in _count(n)),
    )  # fmt: skip


def _count(n: int) -> range:
    return range(1, n + 1)


def start(tanks: int = 1) -> np.ndarray:
    """The first state: empty tanks (:math:`10^{-4}` in the authors' script) at 60 degrees."""
    return np.r_[np.full(4 * tanks, START), np.full(tanks, T_IN)]


def costs(tanks: int = 1) -> tuple:
    """``(stage(x, u, u_before), final(x))`` of eq. (10) for rows, with the weights of the authors'
    script. Its weight on a change of the jacket temperature is meant to be 0.001 in units of the
    feed; an index in the script that is off by one leaves the first jacket at the full 0.001 and
    reduces the weight of the first feed of A instead. Kept here, for the same costs."""
    n = int(tanks)
    share = np.r_[np.ones(n - 1), n]
    change = np.full(3 * n, 1e-3)
    for i in range(n):
        change[-i] /= 60.0**2 / 1.5**2

    def off(x):
        return sum(
            share[i] * ((x[:, 2 * n + i] - 1.5) ** 2 + 0.5 * x[:, 3 * n + i] ** 2) for i in range(n)
        )

    def stage(x, u, before):
        out = off(x) + sum(change[j] * (u[:, j] - before[:, j]) ** 2 for j in range(3 * n))
        for kind in (0, n):
            out = out + (sum(u[:, kind + i] for i in range(n)) - FEED) ** 2
        return out + sum(1e-4 / 3600 * (u[:, 2 * n + i] - 20.0) ** 2 for i in range(n))

    return stage, lambda x: 10 * off(x)


def benchmark() -> Benchmark:
    """The reactor of [heinlein2025robust] with one tank."""
    system = cascade(1)
    return Benchmark(
        id="reactor_cascade_1",
        catalogue_id="C13",
        title="Stirred tank with uncertain reactions",
        system=system,
        sets={"X": system.state_space, "U": system.input_space},
        spec=Specification(
            "safety", {"safe": system.state_space},
            description="20 to 80 degrees and at most 0.12 of the side product",
        ),
        tags={"nonlinear", "bounded_noise", "continuous_time", "python_only"},
        source=Source(
            "heinlein2025robust", "Sec. V, unnumbered equations", "numbers from the authors' script"
        ),
        setup={
            "parameters": {
                "V_R": VOLUME, "V_out": FLOW, "E_1": E1, "E_2": E2, "rho_cp": HEAT, "k_A": JACKET,
                "T_in": T_IN, "spread": SPREAD,
            },
            "tau": TAU,
            "start": start(1).tolist(),
        },
        reported={"cost_open_loop": 1.49, "cost_closed_loop": 1.29},
        status="verified",
        notes=(
            "The paper prints the equations; all numbers are from the authors' script, which has "
            "no licence, so only the numbers were taken over.",
            "ddma.benchmarks.reactor_cascade.cascade(3) and cascade(5) are the larger ones of "
            "Table I of [heinlein2025robust].",
        ),
    )  # fmt: skip
