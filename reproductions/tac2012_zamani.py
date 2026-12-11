"""Zamani, Pola, Mazo and Tabuada, "Symbolic models for nonlinear control systems without
stability assumptions", IEEE TAC 57(7), 1804-1809, 2012 (arXiv:1002.0822v4), Sec. 5,
recomputed with ``ddma.methods.forward_complete``.

The paper's example is the vehicle (5.1), a = 0.5, b = 1, inputs (v0, delta) in
U = [-1, 1]^2 held constant over tau = 0.3, input curves with values in [U]_0.3, the bound
beta(r, t) = (1 + 1.267 t) r, D = [0, 10]^2 x [-pi, pi], eps = theta = eta = 0.2, target
W = [9, 9.5] x [0, 0.5] (reach and stay), obstacles drawn but not printed, start
(0.4, 0.4, 0). The paper reports no state counts or run times.

1. The constant 1.267 of beta: for equal inputs |d/dt (x - x')| <= |v0| / cos(alpha)
   |theta - theta'| and theta - theta' is constant, so beta(r, t) = (1 + c t) r with
   c = max |v0| / cos(alpha) [elementary]; c over U and over [U]_0.3, and the exact largest
   ratio ||x(tau) - x'(tau)|| / ||x(0) - x'(0)|| from the closed form.
2. The paper's closed-form solution against ddma's vehicle flow (the printed y(t) has the
   wrong sign).
3. S_qD with the paper's parameters: lattice size, inputs, transitions; the radius of (4.1).
4. The specification on S_qD: reach W (no obstacles, so the most favourable case), and stay
   in W; the start (0.4, 0.4, 0).
5. A grid of the same resolution and the same inputs, Reissig et al. 2017 feedback refinement
   abstraction (ddma.methods.symbolic, growth bound of Thm. VIII.5 for the vehicle), reach W
   avoiding the SCOTS obstacles of ddma's maze entries: the target is reachable at this
   resolution with that transition rule.
6. (``--full``) S_qD with eta = theta = eps = 0.1.

Run: ``python reproductions/tac2012_zamani.py [--full]``.
"""

from __future__ import annotations

import sys

import numpy as np

from ddma import reach_avoid, safety
from ddma.benchmarks import vehicle_maze as vm
from ddma.core import Box
from ddma.methods.forward_complete import build_symbolic_model

A_, B_ = 0.5, 1.0
TAU = 0.3
D = Box([0.0, 0.0, -np.pi], [10.0, 10.0, np.pi])
W_LO, W_HI = np.array([9.0, 0.0]), np.array([9.5, 0.5])
START = np.array([0.4, 0.4, 0.0])
AXIS = np.arange(-3, 4) * 0.3  # [-1, 1]_0.3
INPUTS = np.array(np.meshgrid(AXIS, AXIS, indexing="ij")).reshape(2, -1).T


def beta_paper(r, t, u=None):
    """beta(r, t) = (1 + 1.267 t) r as printed (Sec. 5)."""
    return (1.0 + 1.267 * t) * float(np.max(r))


def closed_form(x, u, t, printed_y=True):
    """The paper's solution of (5.1) for constant inputs (Sec. 5); ``printed_y=False`` flips
    the sign of the y bracket (the printed one has the wrong sign, literature errata)."""
    x = np.atleast_2d(x)
    v0, de = u
    al = np.arctan(A_ * np.tan(de) / B_)
    th0 = x[:, 2]
    if np.tan(de) != 0:
        k = B_ / (np.cos(al) * np.tan(de))
        w = v0 / B_ * np.tan(de) * t
        x1 = k * (np.sin(al + w + th0) - np.sin(al + th0)) + x[:, 0]
        y_br = np.cos(al + w + th0) - np.cos(al + th0)
        x2 = (k if printed_y else -k) * y_br + x[:, 1]
        return np.stack([x1, x2, th0 + w], axis=1)
    return np.stack([v0 * np.cos(th0) * t + x[:, 0], v0 * np.sin(th0) * t + x[:, 1], th0], 1)


def step(X, u):
    return vm.flow(X, np.broadcast_to(u, (len(X), 2)), TAU)


def item_1():
    def c(d_max):
        return np.sqrt(1 + (A_ * np.tan(d_max) / B_) ** 2)

    print(f"1. c = max |v0|/cos(alpha): over U {c(1.0):.5f}, over [U]_0.3 {c(0.9):.5f} "
          "(printed 1.267)")  # fmt: skip

    # exact supremum at tau of ||x(tau) - x'(tau)|| / ||x(0) - x'(0)|| for equal constant
    # inputs, from the closed form: the position error grows by
    # |v0| / cos(alpha) * 2 sin(|w| tau / 2) / |w| |theta - theta'| (w = v0 tan(delta) / b),
    # |v0| tau |theta - theta'| for w = 0 [elementary]
    def gain(v0, de):
        w = abs(v0 * np.tan(de) / B_)
        if w < 1e-12:
            return abs(v0) * TAU
        al = np.arctan(A_ * np.tan(de) / B_)
        return abs(v0) / np.cos(al) * 2 * np.sin(w * TAU / 2) / w

    fine = np.linspace(-1, 1, 401)
    sup_u = 1 + max(gain(a, b) for a in fine for b in fine)
    sup_q = 1 + max(gain(a, b) for a, b in INPUTS)
    print(f"   exact largest ratio at tau = 0.3: over U {sup_u:.5f}, over [U]_0.3 {sup_q:.5f}; "
          f"beta(1, 0.3) = {beta_paper(1.0, TAU):.4f}")  # fmt: skip


def item_2():
    rng = np.random.default_rng(1)
    x = rng.uniform([0, 0, -np.pi], [10, 10, np.pi], (500, 3))

    def err(printed_y, cols):
        return max(
            float(np.max(np.abs(closed_form(x, u, TAU, printed_y) - step(x, u))[:, cols]))
            for u in INPUTS
        )

    print(
        "2. paper's closed form vs ddma's vehicle flow: x and theta agree within 1e-12: "
        f"{err(True, [0, 2]) < 1e-12}; printed y: max difference {err(True, [1]):.3f}; "
        f"y with the sign of its bracket flipped agrees within 1e-12: {err(False, [1]) < 1e-12}"
    )


def _model(eta):
    return build_symbolic_model(
        step, D, INPUTS, beta_paper, eta=eta, tau=TAU, eps=eta, theta=eta,
        flow_certified=True, beta_certified=True,
    )  # fmt: skip


def _in_w(m):
    P = m.points
    tol = 1e-9
    return np.all((P[:, :2] >= W_LO - tol) & (P[:, :2] <= W_HI + tol), axis=1)


def item_3_4(eta, label):
    m = _model(eta)
    print(
        f"{label} S_qD with eta = theta = eps = {eta}: lattice {'x'.join(map(str, m.X.shape))} "
        f"= {m.n_states} states, {m.n_inputs} inputs, {m.n_transitions()} transitions, "
        f"{100 * m.enabled.mean():.1f} % of pairs enabled; radius of (4.1) "
        f"{m.radius[0, 0]:.4f}; relation status {m.guarantee.status or 'published'}"
    )
    W = _in_w(m)
    per_axis = [int(np.unique(m.points[W][:, i]).size) for i in (0, 1)]
    q0 = m.index_of(START)[0]
    r = reach_avoid(m, W)
    s = safety(m, W)
    print(
        f"   W holds {W.sum()} lattice points ({per_axis[0]} x {per_axis[1]} positions); "
        f"reach W (no obstacles): {int(r.domain.sum())} winning states, "
        f"{int((r.domain & ~W).sum())} outside W, start winning: {bool(r.domain[q0])}; "
        f"stay in W: {int(s.domain.sum())} winning states"
    )


def item_5():
    from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction

    def lipschitz(u):  # Reissig et al. 2017, Sec. IX-A: L13 = L23 = |u1| sqrt(tan(u2)^2/4 + 1)
        lu = abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)
        return np.array([[0.0, 0.0, lu], [0.0, 0.0, lu], [0.0, 0.0, 0.0]])

    G = LipschitzGrowthBound(lipschitz, TAU, np.zeros(3))
    # same resolution and inputs: cells of width 0.2 centred at the lattice points in x1, x2,
    # 31 cells tiling [-pi, pi] in x3 (width 0.203). With x3 cells of width exactly 0.2
    # centred at the lattice (X3 = [-3.1, 3.1]) the start does not win (2964 cells): the x3
    # growth box then has the width of one cell and its ends tend to fall on cell faces,
    # so most pairs get two x3 successor cells (closed cells)
    X = Box([-0.1, -0.1, -np.pi], [10.1, 10.1, np.pi])
    abst = build_abstraction(lambda X, u, w: vm.flow(X, u, TAU), X, INPUTS, [51, 51, 31], G)
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    avoid = np.zeros(abst.n_states, bool)
    for Bx in vm.obstacles().members:
        avoid |= np.all((lo <= Bx.hi) & (hi >= Bx.lo), axis=1)
    target = np.all((lo[:, :2] >= W_LO - 1e-9) & (hi[:, :2] <= W_HI + 1e-9), axis=1) & ~avoid
    # target cells: the cells (width 0.2, centred at lattice points) inside W (rounding slack)
    r = reach_avoid(abst, target, avoid)
    q0 = abst.X.locate(START[None])[0]
    q0 = int(np.ravel_multi_index(tuple(q0), abst.X.shape))
    print(
        f"5. same resolution and inputs, feedback refinement (Reissig et al. 2017, growth bound "
        f"of Thm. VIII.5), reach W avoiding the SCOTS obstacles: {int(r.domain.sum())} "
        f"winning cells, start winning: {bool(r.domain[q0])}"
    )


if __name__ == "__main__":
    item_1()
    item_2()
    item_3_4(0.2, "3-4.")
    item_5()
    if "--full" in sys.argv:
        item_3_4(0.1, "6.")
