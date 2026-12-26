"""Kido, Sedwards and Hasuo, "Bounding errors due to switching delays in incrementally stable
switched systems", ADHS 2018 (IFAC-PapersOnLine 51(16), 247-252; read as arXiv:1712.06311v2):
every reported number, and controllers that work when the switches come late.

Source: `kido2018bounding`, Sec. 7 (boost DC-DC converter) and App. B (water tank).

1. Converter, tau = 0.5, switches up to delta0 = 0.0005 late: nu and the error bound eps1.
2. The controller that Sec. 7 sketches would keep the system without delay in the safe set shrunk
   by eps1 on every side. An outer estimate of the states from which this is possible is empty.
3. Controllers that do exist: for delta0 = 0.0002 in the safe set of the source, and for its
   delta0 = 0.0005 in that set enlarged by the precision, as Girard, Pola and Tabuada 2010 do.
   Both run in closed loop with random and extreme delays.
4. Water tank, tau = 10, delta0 = 0.1: the constants, the error bound, and a simple controller.

Run: python reproductions/adhs2018_kido.py
"""

from __future__ import annotations

import numpy as np

from ddma.benchmarks.dcdc_boost import A1, A2, B
from ddma.core import Box
from ddma.methods.late_switches import build_late_switch_model, late_switch_error, mode_gap
from ddma.methods.switched_symbolic import (
    affine_flow,
    switched_certificate,
    switched_safety_controller,
)

TAU, DELTA0, KAPPA = 0.5, 0.0005, 0.014
M = np.array([[1.0224, 0.0084], [0.0084, 1.0031]])
SAFE = Box([1.3, 5.7], [1.7, 5.8])
MODES = [(A1, B), (A2, B)]


def converter_bound(c):
    eps1 = late_switch_error(0.41, DELTA0, TAU, KAPPA)
    print(f"1. converter: nu = 0.41 gives eps1 = {eps1:.7f} (printed 0.0294176)")
    # what the growth can add to the decay of V, with the system without delay in the safe set
    nu = mode_gap(MODES, M, SAFE, same_state=True)
    ours = late_switch_error(nu, DELTA0, TAU, c.rate, alpha=c.alpha_lo)
    print(f"   nu on the safe set: {nu:.4f} (printed 0.41), eps1 = {ours:.5f} with it")
    return eps1


def outer_kernel(r, n=(600, 400)):
    """Share of the safe set shrunk by ``r`` that can stay in it: at least the true share. A grid
    point survives if the grid point nearest to its successor in some mode is a survivor or one of
    the 8 points around one. That covers all states nearest to it: half a spacing is lost for the
    survivor, half for the rounding of the successor, and ``spread`` for the state."""
    lo, hi = SAFE.lo + r, SAFE.hi - r
    axes = [np.linspace(lo[i], hi[i], n[i]) for i in range(2)]
    h = np.array([a[1] - a[0] for a in axes])
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    moves = []
    for A, b in MODES:
        F = affine_flow(A, b, TAU)
        spread = (np.abs(F.Phi) @ (h / 2) / h).max()
        assert spread + 0.5 + 0.5 < 2  # so the whole numbers differ by at most 1
        k = np.rint((F(X) - lo) / h).astype(int)
        moves.append((k + 2, np.all((k >= -1) & (k <= np.array(n)), axis=1)))
    alive = np.ones(n, bool)
    while True:
        padded = np.pad(alive, 2)
        wide = np.zeros_like(padded)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                wide |= np.roll(padded, (a, b), (0, 1))
        new = np.zeros(len(X), bool)
        for k, ok in moves:
            new[ok] |= wide[k[ok, 0], k[ok, 1]]
        new = new.reshape(n) & alive
        if np.array_equal(new, alive):
            return alive.sum() / ((n[0] - 1) * (n[1] - 1))  # cells at the border are smaller
        alive = new


def no_controller(eps1):
    print("2. can the system without delay stay in the safe set shrunk by r on every side?")
    for r in (0.0, 0.01, 0.02, 0.029, eps1):
        print(f"   r = {r:.4f}: from at most {100 * outer_kernel(r):.1f} % of the shrunk set")


def run_late(model, ctrl, X, steps, rng, extreme):
    """Closed loop of the late converter; the largest distance of a state outside ``ctrl.safe``."""
    plant, old = model.late_system(), rng.integers(1, 3, len(X)).astype(float)
    worst = 0.0
    for _ in range(steps):
        u, ok = ctrl.safe_inputs(X)
        assert ok.all()
        late = rng.uniform(0, model.delta0, len(X))
        if extreme:
            late = np.where(late > model.delta0 / 2, model.delta0, 0.0)
        X = plant.dynamics(X, u, np.column_stack([late, old]))
        old = u[:, 0]
        worst = max(worst, float(np.maximum(ctrl.safe.lo - X, X - ctrl.safe.hi).max()))
    return worst


def controllers(c):
    print("3. controllers for the late converter that read the state every period")
    rng = np.random.default_rng(0)
    for delta0, grid, where in ((0.0002, 0.012, "the safe set"), (DELTA0, 0.026, "enlarged by")):
        m = build_late_switch_model(
            MODES, SAFE, TAU, delta0, eta=c.max_eta(grid, TAU), certificate=c,
            flow_error_certified=True,
        )  # fmt: skip
        S = SAFE
        if where == "enlarged by":
            S, where = Box(SAFE.lo - m.eps, SAFE.hi + m.eps), f"the set enlarged by {m.eps:.4f}"
        ctrl = switched_safety_controller(m, S)
        print(
            f"   delta0 = {delta0}: precision {m.eps:.5f} = {m.eps_delay:.5f} (delay) + "
            f"{m.eps_grid:.5f} (lattice), {m.n_points} points, {ctrl.n_winning} winning in {where}"
        )
        Q = m.points[ctrl.winning]
        X = Q[rng.integers(0, len(Q), 100)]
        out = [run_late(m, ctrl, X, 300, rng, extreme) for extreme in (False, True)]
        print(f"   100 runs of 300 periods, twice: a state left the set: {max(out) > 0}")


def tank():
    """x' = -sqrt(x)/5 (OFF), x' = (11 - x)/10 (ON); V_OFF = |e^sqrt(x) - e^sqrt(y)|,
    V_ON = sqrt(6) |x - y|, rate 1/10, alpha(s) = s, safe set [1, 10]."""
    tau, delta0, kappa = 10.0, 0.1, 0.1
    printed = 2 * np.sqrt(6) / 3
    print("4. water tank")
    print(
        f"   printed mu = {printed:.4f}, nu' = 2.94: eps = "
        f"{late_switch_error(2.94, delta0, tau, kappa, mu=printed):.6f} (printed 0.747678)"
    )
    # V_ON / V_OFF lies between sqrt(6) / g for the largest and smallest slope g of e^sqrt(x),
    # g(x) = e^sqrt(x) / (2 sqrt(x)), which grows on [1, 10]
    slope = [np.exp(np.sqrt(x)) / (2 * np.sqrt(x)) for x in (1.0, 10.0)]
    mu = max(np.sqrt(6) / slope[0], slope[1] / np.sqrt(6))
    ratio = np.sqrt(6) * 0.1 / (np.exp(np.sqrt(1.1)) - np.exp(1.0))
    print(f"   V_ON <= mu V_OFF needs mu = {mu:.4f}; at x = 1, y = 1.1 the ratio is {ratio:.4f}")
    # plant OFF, model ON: V_ON grows by sqrt(6) (sqrt(x)/5 + (11 - y)/10) if x < y, most at 1, 1.
    # Plant ON, model OFF: V_OFF grows by g(x) (11 - x)/10 + e^sqrt(y)/10 if x > y, most at y = x
    on = 1.2 * np.sqrt(6)
    s = np.linspace(1, 10, 100001)
    off = float(np.max(np.exp(np.sqrt(s)) * ((11 - s) / (2 * np.sqrt(s)) + 1) / 10))
    nu = max(on, off)
    print(f"   nu' = {nu:.4f} (V_ON {on:.4f}, V_OFF {off:.4f})")
    eps = late_switch_error(nu, delta0, tau, kappa, mu=mu)
    print(f"   eps with these constants: {eps:.4f}")
    for k in (1, 2, 5):
        print(
            f"   after {k} switches: "
            f"{late_switch_error(nu, delta0, tau, kappa, mu=mu, switches=k):.4f}"
        )

    def flow(on, x, t):
        return np.where(on, 11 - (11 - x) * np.exp(-t / 10), (np.sqrt(x) - t / 10) ** 2)

    # OFF from 5.75 upwards, else ON: the system without delay stays in [1 + eps, 10 - eps]
    lo, hi = 1 + eps, 10 - eps
    ends = [
        flow(False, 5.75, tau),
        flow(False, hi, tau),
        flow(True, lo, tau),
        flow(True, 5.75, tau),
    ]
    inside = min(ends) >= lo and max(ends) <= hi
    print(f"   OFF from level 5.75 upwards, else ON: stays in [{lo:.3f}, {hi:.3f}]: {inside}")
    rng = np.random.default_rng(1)
    y = rng.uniform(lo, hi, 2000)
    x, old, worst = y.copy(), y < 5.75, 0.0
    for _ in range(200):
        new = y < 5.75
        late = delta0 * rng.integers(0, 2, len(x))
        xm, ym = flow(old, x, late), flow(new, y, late)
        x, y, old = flow(new, xm, tau - late), flow(new, y, tau), new
        worst = max(worst, float(np.abs(xm - ym).max()))
        assert x.min() >= 1 and x.max() <= 10
    print(f"   largest error in 2000 runs of 200 periods: {worst:.3f}")


if __name__ == "__main__":
    certificate = switched_certificate([A1, A2], P=M)
    no_controller(converter_bound(certificate))
    controllers(certificate)
    tank()
