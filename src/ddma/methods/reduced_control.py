"""Control through a reduced model (theory register R-0036).

The scheme (design doc of the model-reduction track, step 2; the discrete-time,
no-measurement case of the hierarchical scheme of [girard2009hierarchical]):

1. **Reduce.** :func:`balanced_reduction` reduces a stable discrete-time
   :class:`~ddma.core.LinearSystem` plant :math:`x^+ = A x + B u + E w + c`, :math:`y = C x`,
   by balanced truncation [tran2017order] in deviation coordinates around the steady state
   at a reference input and disturbance. The reduced model keeps the control input :math:`u`
   and drops the disturbance :math:`w`: the controller does not measure it, so the reduced
   model cannot follow it.
2. **Error range.** :func:`error_range` gives the exact range of the output error
   :math:`y_k - \\hat y_k` at each step :math:`k \\le N`, over every initial state of the box
   :math:`X_0` (paired as :math:`\\hat x_0 = M x_0 + m`), every input sequence in the box
   :math:`U` and every disturbance sequence in the box :math:`W` (R-0036, Proposition 4;
   with :math:`W = \\{0\\}` and no affine terms it equals
   :func:`ddma.methods.reduction.error_range`).
3. **Shrink the specification** by that range, step by step, and **synthesise** on a grid of
   the reduced model: :func:`build_reduced_abstraction` (box images by Anas Makdesi's
   bounded-derivative cones, [makdesi2023thesis] Sec. 3.1.2, through
   :class:`ddma.methods.jacobian_image.JacobianBoundImage`; with the exact, constant Jacobian of a
   linear model they are the exact box hulls) and :func:`ddma.safety_horizon` (backward
   recursion, R-0036 Theorem 2).
4. **Refine.** :class:`ReducedModelController` reads the plant state once, sets its memory to
   the paired reduced state and then runs the reduced model on the inputs it applies, choosing
   them from the grid controller. It never measures the plant again. R-0036, Theorem 1:
   every plant run from a certified initial state keeps the output in the safe box up to the
   horizon, for every disturbance sequence in :math:`W`.

**Measured version** (theory register R-0038): :func:`control_through_reduction_measured` keeps
the reduced model as memory but measures the plant state every step and applies the interface
:math:`u = \\hat u + K (x - V \\hat x - x_s)` of [girard2009hierarchical] (Thm. 2, here in
discrete time, with unmeasured disturbances and no matching condition), with exact per-step
ranges of the output error and of the feedback part of the input
(:func:`interface_ranges`) so that the input stays in ``U``; :class:`MeasuredPlan` is the
measured reference without reduction.

For comparison :func:`full_state_horizon` runs the same finite-horizon synthesis on a grid of
the **full** plant (same box images, disturbance included) with a controller that measures
the plant state at every step (feedback refinement, [reissig2017feedback] Thm. VI.3).

Rounding: the error range is widened by a relative margin ``ROUND`` (1e-9 of the magnitudes of
its terms, plus 1e-12) to cover floating-point error in the sums (R-0036, Remark 6). The box
images get the relative 1e-12 margin of the grid builder; the cell output intervals and the
controller's floating-point memory are not rounded separately: their rounding errors (about
1e-14 relative) are covered by the error range's pad (about 2e-8 on the building entries).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import Box, Citation, ErrorBound, Guarantee, LinearSystem, SpecificationSatisfied
from ..core.system.timedomain import DiscreteTime

__all__ = [
    "ROUND",
    "ReducedModel",
    "ReducedModelController",
    "StateFeedbackHorizonController",
    "ReducedControlResult",
    "steady_state",
    "balanced_reduction",
    "projected_reduction",
    "error_range",
    "state_range",
    "build_reduced_abstraction",
    "output_masks",
    "control_through_reduction",
    "full_state_horizon",
    "Interface",
    "lqr_gain",
    "balanced_interface",
    "interface_ranges",
    "restrict_to_input_margin",
    "MeasuredReducedModelController",
    "control_through_reduction_measured",
    "MeasuredPlan",
]

#: relative rounding margin of the error range (R-0036, Remark 6)
ROUND = 1e-9

#: related scheme (with an interface that measures the plant); R-0036 is the no-measurement case
GP09 = Citation("girard2009hierarchical", "Sec. 2 (related scheme, with a measuring interface)")
REISSIG = Citation("reissig2017feedback", "Def. V.2, Thm. VI.3")
SPEC = "output_safety_control"


def _box(S, n: int, name: str) -> Box:
    if not isinstance(S, Box):
        lo, hi = S
        S = Box(np.asarray(lo, float), np.asarray(hi, float))
    if S.lo.shape != (n,):
        raise ValueError(f"{name} must have dimension {n}, got {S.lo.shape}")
    if not (np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
        raise ValueError(f"{name} must be bounded")
    return S


def _check_plant(plant) -> None:
    if not isinstance(plant, LinearSystem):
        raise TypeError("the plant must be a ddma.core.LinearSystem")
    if not isinstance(plant.time, DiscreteTime):
        raise ValueError("the plant must be in discrete time (sample it first)")
    if np.any(plant.D):
        raise ValueError("the plant must have no feedthrough (D = 0)")


def steady_state(plant, u, w=None) -> np.ndarray:
    """The steady state :math:`x_s = (I - A)^{-1}(B u + E w + c)` of a discrete-time linear
    plant at the constant input ``u`` and disturbance ``w`` (default 0)."""
    _check_plant(plant)
    n = plant.A.shape[0]
    rhs = plant.B @ np.atleast_1d(np.asarray(u, float)) + plant.c
    if plant.E.shape[1]:
        w = np.zeros(plant.E.shape[1]) if w is None else np.atleast_1d(np.asarray(w, float))
        rhs = rhs + plant.E @ w
    return np.linalg.solve(np.eye(n) - plant.A, rhs)


@dataclass(frozen=True, eq=False)
class ReducedModel:
    """A reduced model of a plant and the pairing of initial states.

    - ``plant``: the full discrete-time plant :math:`x^+ = A x + B u + E w + c`, :math:`y = C x`;
    - ``system``: the reduced model :math:`\\hat x^+ = \\hat A \\hat x + \\hat B u + \\hat c`
      (same inputs, no disturbance), output :math:`\\hat y = \\hat C \\hat x +` ``y_offset``;
    - ``M`` (r, n), ``m`` (r,): the pairing :math:`\\hat x_0 = M x_0 + m`;
    - ``order``, ``method`` (how it was made), ``truncation`` (the
      :class:`ddma.methods.reduction.BalancedTruncation` behind it, if any), ``reference`` (the
      steady state the deviation coordinates are taken around).
    """

    plant: Any
    system: Any
    M: np.ndarray
    m: np.ndarray
    y_offset: np.ndarray
    order: int
    method: str = ""
    truncation: Any = None
    reference: Any = None

    def pair(self, x0) -> np.ndarray:
        """The paired reduced initial state(s) :math:`M x_0 + m` (rows allowed)."""
        return np.asarray(x0, float) @ self.M.T + self.m

    def output(self, xr) -> np.ndarray:
        """The reduced output :math:`\\hat C \\hat x +` ``y_offset`` (rows allowed)."""
        return np.asarray(xr, float) @ self.system.C.T + self.y_offset

    def step(self, xr, u) -> np.ndarray:
        """One step of the reduced model (rows allowed)."""
        s = self.system
        return np.asarray(xr, float) @ s.A.T + np.asarray(u, float) @ s.B.T + s.c


def balanced_reduction(plant, order: int, u_ref, w_ref=None) -> ReducedModel:
    """Balanced truncation of the plant to ``order`` states in deviation coordinates around the
    steady state :math:`x_s` at ``u_ref`` and ``w_ref`` (:func:`steady_state`).

    The deviation system :math:`(A, B, C)` (control input only) is reduced by
    :func:`ddma.methods.reduction.balanced_truncation` ([tran2017order], Sec. 3.1, square-root form,
    discrete time); the reduced model in the plant's input is
    :math:`\\hat x^+ = \\hat A \\hat x + \\hat B u - \\hat B u_{ref}`,
    :math:`\\hat y = \\hat C \\hat x + C x_s`, paired by :math:`\\hat x_0 = W^\\top (x_0 - x_s)`.
    The disturbance is left out of the reduction: its whole effect goes into
    :func:`error_range`.
    """
    from .reduction import balanced_truncation

    _check_plant(plant)
    n = plant.A.shape[0]
    u_ref = np.atleast_1d(np.asarray(u_ref, float))
    xs = steady_state(plant, u_ref, w_ref)
    dev = LinearSystem(
        A=plant.A,
        B=plant.B,
        C=plant.C,
        state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
        input_space=plant.input_space,
        time=plant.time,
        name=plant.name,
    )
    bt = balanced_truncation(dev, order)
    r = bt.reduced
    k = int(order)
    reduced = LinearSystem(
        A=r.A,
        B=r.B,
        c=-(r.B @ u_ref),
        C=r.C,
        state_space=Box(np.full(k, -np.inf), np.full(k, np.inf)),
        input_space=plant.input_space,
        time=plant.time,
        name=(plant.name + " " if plant.name else "") + f"(balanced truncation, k={k})",
    )
    return ReducedModel(
        plant=plant,
        system=reduced,
        M=bt.W.T.copy(),
        m=-(bt.W.T @ xs),
        y_offset=plant.C @ xs,
        order=k,
        method="balanced truncation in deviation coordinates (tran2017order Sec. 3.1)",
        truncation=bt,
        reference={"x_s": xs, "u_ref": u_ref, "w_ref": w_ref},
    )


def projected_reduction(plant, M, V, u_ref, w_ref=None, *, method: str = "projection"):
    """The :class:`ReducedModel` of a projection with matrices ``M`` (r, n) and ``V`` (n, r) in
    deviation coordinates around the steady state :math:`x_s` at ``u_ref`` and ``w_ref``:
    :math:`\\hat x^+ = M A V \\hat x + M B (u - u_{ref})`, :math:`\\hat y = C V \\hat x + C x_s`,
    paired by :math:`\\hat x_0 = M (x_0 - x_s)`. Any matrices are allowed: :func:`error_range`
    computes the error of whatever model results. ``method`` names the choice of the matrices.
    The disturbance is left out, as in :func:`balanced_reduction`."""
    _check_plant(plant)
    n = plant.A.shape[0]
    M, V = np.atleast_2d(np.asarray(M, float)), np.atleast_2d(np.asarray(V, float))
    k = M.shape[0]
    if M.shape != (k, n) or V.shape != (n, k):
        raise ValueError(f"M must have shape (r, {n}) and V shape ({n}, r)")
    u_ref = np.atleast_1d(np.asarray(u_ref, float))
    xs = steady_state(plant, u_ref, w_ref)
    B = M @ plant.B
    reduced = LinearSystem(
        A=M @ plant.A @ V,
        B=B,
        c=-(B @ u_ref),
        C=plant.C @ V,
        state_space=Box(np.full(k, -np.inf), np.full(k, np.inf)),
        input_space=plant.input_space,
        time=plant.time,
        name=(plant.name + " " if plant.name else "") + f"({method}, k={k})",
    )
    return ReducedModel(
        plant=plant,
        system=reduced,
        M=M,
        m=-(M @ xs),
        y_offset=plant.C @ xs,
        order=k,
        method=method,
        reference={"x_s": xs, "u_ref": u_ref, "w_ref": w_ref, "P": V},
    )


def error_range(model: ReducedModel, X0, U, W=None, *, steps: int):
    """Exact range of the output error :math:`y_k - \\hat y_k`, :math:`k = 0, \\dots,` ``steps``,
    over every :math:`x_0 \\in X_0` (paired by ``model.pair``), every input sequence in the
    box ``U`` (shared) and every disturbance sequence in the box ``W`` (plant only).

    R-0036, Proposition 4: the error is affine in the independent box-valued arguments, so its
    range is the centre value plus or minus the sum of absolute coefficients times the
    half-widths, attained at vertices (the form of [leguernic2010reachability], Props. 1-2,
    for the error system). Returns ``(lo, hi)``, each (steps + 1, p), widened by the rounding
    margin :data:`ROUND`.
    """
    plant, red = model.plant, model.system
    _check_plant(plant)
    n, m_u = plant.B.shape
    X0 = _box(X0, n, "X0")
    U = _box(U, m_u, "U")
    n_w = plant.E.shape[1]
    if n_w:
        if W is None:
            raise ValueError("the plant has a disturbance: give the box W")
        W = _box(W, n_w, "W")
        wc, wr = 0.5 * (W.lo + W.hi), 0.5 * (W.hi - W.lo)
    x0c, x0r = 0.5 * (X0.lo + X0.hi), 0.5 * (X0.hi - X0.lo)
    uc, ur = 0.5 * (U.lo + U.hi), 0.5 * (U.hi - U.lo)
    A, B, C, E, c = plant.A, plant.B, plant.C, plant.E, plant.c
    Ar, Br, Cr, cr = red.A, red.B, red.C, red.c
    P, Pr = C.copy(), Cr.copy()  # C A^k, Cr Ar^k
    p = C.shape[0]
    N = int(steps)
    lo, hi = np.zeros((N + 1, p)), np.zeros((N + 1, p))
    sum_c, sum_r, sum_mag = np.zeros(p), np.zeros(p), np.zeros(p)
    P_prev = Pr_prev = None  # C A^{k-1}, Cr Ar^{k-1}
    for k in range(N + 1):
        if k > 0:  # add the terms of step k - 1 (powers A^{k-1}, Ar^{k-1}: P_prev, Pr_prev)
            Gu = P_prev @ B - Pr_prev @ Br
            Gc = P_prev @ c - Pr_prev @ cr
            sum_c += Gu @ uc + Gc
            sum_r += np.abs(Gu) @ ur
            sum_mag += np.abs(Gu) @ np.abs(uc) + np.abs(Gc)
            if n_w:
                Gw = P_prev @ E
                sum_c += Gw @ wc
                sum_r += np.abs(Gw) @ wr
                sum_mag += np.abs(Gw) @ np.abs(wc)
        G0 = P - Pr @ model.M
        centre = G0 @ x0c - Pr @ model.m + sum_c - model.y_offset
        rad = np.abs(G0) @ x0r + sum_r
        mag = np.abs(G0) @ np.abs(x0c) + np.abs(Pr @ model.m) + sum_mag + np.abs(model.y_offset)
        pad = ROUND * (mag + rad) + 1e-12
        lo[k], hi[k] = centre - rad - pad, centre + rad + pad
        P_prev, Pr_prev = P, Pr
        P, Pr = P @ A, Pr @ Ar
    return lo, hi


def state_range(A, B, c, X0, U, *, steps: int, M=None, m=None, E=None, W=None):
    """Exact componentwise range of the state :math:`z_k` of :math:`z^+ = A z + B u + E w + c`
    from :math:`z_0 = M x_0 + m`, :math:`x_0 \\in X_0`, inputs in ``U``, disturbances in ``W``,
    at each step :math:`k \\le` ``steps`` (the same sum of absolute coefficients as
    :func:`error_range` with the identity output). Returns ``(lo, hi)`` (steps + 1, n_z)."""
    A = np.asarray(A, float)
    nz = A.shape[0]
    B = np.asarray(B, float).reshape(nz, -1)
    c = np.zeros(nz) if c is None else np.asarray(c, float)
    M = np.eye(nz) if M is None else np.asarray(M, float)
    m = np.zeros(nz) if m is None else np.asarray(m, float)
    X0 = _box(X0, M.shape[1], "X0")
    U = _box(U, B.shape[1], "U")
    x0c, x0r = 0.5 * (X0.lo + X0.hi), 0.5 * (X0.hi - X0.lo)
    uc, ur = 0.5 * (U.lo + U.hi), 0.5 * (U.hi - U.lo)
    has_w = E is not None and np.asarray(E).size
    if has_w:
        E = np.asarray(E, float)
        W = _box(W, E.shape[1], "W")
        wc, wr = 0.5 * (W.lo + W.hi), 0.5 * (W.hi - W.lo)
    N = int(steps)
    lo, hi = np.zeros((N + 1, nz)), np.zeros((N + 1, nz))
    P = np.eye(nz)
    sc, sr = np.zeros(nz), np.zeros(nz)
    Pp = None  # A^{k-1}
    for k in range(N + 1):
        if k > 0:
            sc += Pp @ B @ uc + Pp @ c
            sr += np.abs(Pp @ B) @ ur
            if has_w:
                sc += Pp @ E @ wc
                sr += np.abs(Pp @ E) @ wr
        G = P @ M
        centre = G @ x0c + P @ m + sc
        rad = np.abs(G) @ x0r + sr
        lo[k], hi[k] = centre - rad, centre + rad
        Pp = P
        P = A @ P
    return lo, hi


def _linear_image(A, B, c, w_lo=0.0, w_hi=0.0, origin=""):
    from .jacobian_image import JacobianBoundImage

    A = np.asarray(A, float)
    B = np.asarray(B, float)
    c = np.asarray(c, float)

    def f(x, u):
        return x @ A.T + u @ B.T + c

    return JacobianBoundImage(
        f,
        A,
        A,
        B,
        B,
        w_lo,
        w_hi,
        points_per_axis=2,
        origin=origin or "exact Jacobian of a linear model",
        certified=True,
    )


def _grid_box(lo, hi, margin: float) -> Box:
    glo, ghi = lo.min(axis=0), hi.max(axis=0)
    w = np.maximum(ghi - glo, 1e-9)
    return Box(glo - margin * w, ghi + margin * w)


def build_reduced_abstraction(model: ReducedModel, X_r: Box, cells, inputs):
    """Grid abstraction of the reduced model on the box ``X_r`` with ``cells`` per axis and the
    input points ``inputs`` (p, m): box images from the bounded-derivative cones
    ([makdesi2023thesis] Sec. 3.1.2;
    :func:`ddma.methods.jacobian_image.build_jacobian_bound_abstraction`)
    with the reduced model's exact Jacobian, which are the exact box hulls. "The reduced state
    lies in the cell" is a feedback refinement relation ([reissig2017feedback] Def. V.2)."""
    from .jacobian_image import build_jacobian_bound_abstraction

    s = model.system
    img = _linear_image(s.A, s.B, s.c, origin="exact Jacobian of the reduced linear model")
    return build_jacobian_bound_abstraction(img, X_r, np.asarray(inputs, float), cells)


def output_masks(abstraction, C, y_offset, safe: Box, elo=None, ehi=None, steps=None):
    """(N + 1, n_q) mask: the output interval :math:`\\hat C [c_q] +` ``y_offset`` of each cell
    lies in the safe box shrunk by the error range at step k, :math:`[s^- - e^-(k),
    s^+ - e^+(k)]` (R-0036; without ``elo``/``ehi`` the safe box itself at every one of
    ``steps + 1`` steps)."""
    X = abstraction.X
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    C = np.asarray(C, float)
    ctr, rad = 0.5 * (lo + hi), 0.5 * (hi - lo)
    oc = ctr @ C.T + np.asarray(y_offset, float)
    orad = rad @ np.abs(C).T
    olo, ohi = oc - orad, oc + orad
    if elo is None:
        elo = ehi = np.zeros((int(steps) + 1, C.shape[0]))
    slo = safe.lo[None, :] - elo  # (N + 1, p); -inf stays -inf
    shi = safe.hi[None, :] - ehi
    return np.all(olo[None] >= slo[:, None], axis=2) & np.all(ohi[None] <= shi[:, None], axis=2)


def _in_start_set(S, x0) -> np.ndarray:
    """Rows of ``x0`` in the box ``S`` (all True when ``S`` is None)."""
    if S is None:
        return np.ones(len(x0), bool)
    return np.all((x0 >= S.lo) & (x0 <= S.hi), axis=1)


def _locate(X, x) -> int | None:
    x = np.atleast_2d(np.asarray(x, float))
    if not X.contains(x)[0]:
        return None
    return int(np.ravel_multi_index(tuple(X.locate(x)[0]), X.shape))


@dataclass(eq=False)
class ReducedModelController:
    """The refined controller of R-0036, Theorem 1: reads the plant state once, then runs the
    reduced model on the inputs it applies and picks them from the grid controller of the
    reduced model. Memory is ``(x_hat, k)``.

    Same methods as :class:`ddma.core.RefinedController`: :meth:`start` (memory from the
    initial plant state, None if it is not certified), :meth:`choose` (``(u, p)``: the input
    and the index of its input point; the plant state argument is ignored),
    :meth:`update` (next memory; the measured plant state argument is ignored).
    """

    model: ReducedModel
    controller: Any  # ddma.HorizonController on the reduced model's grid
    inputs: np.ndarray
    guarantee: Guarantee
    start_set: Any = None  # the box X0 the ranges were computed for (None: not checked)
    measures_plant: bool = field(default=False, init=False)

    @property
    def horizon(self) -> int:
        """Horizon N in steps."""
        return self.controller.horizon

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0``: ``x0`` lies in the start set ``X0`` the error range
        was computed for (when known) and the paired reduced state lies in a cell of the
        winning set at step 0 (R-0036, Corollary 3)."""
        x0 = np.atleast_2d(np.asarray(x0, float))
        xr = self.model.pair(x0)
        X = self.controller.abstraction.X
        out = np.zeros(xr.shape[0], bool)
        inside = X.contains(xr) & _in_start_set(self.start_set, x0)
        if inside.any():
            idx = np.ravel_multi_index(tuple(X.locate(xr[inside]).T), X.shape)
            out[inside] = self.controller.domains[0][idx]
        return out

    def start(self, x0):
        """First memory ``(x_hat_0, 0)``, or None when ``x0`` is not certified."""
        x0 = np.asarray(x0, float).ravel()
        if not self.certified(x0)[0]:
            return None
        return (self.model.pair(x0), 0)

    def choose(self, x_c=None, memory=None, pick: str = "center", rng=None):
        """``(u, p)`` for the memory ``(x_hat, k)``; ``(None, None)`` outside the domain or
        after the horizon. ``pick``: ``"center"`` (first allowed point) or ``"random"``."""
        if memory is None:
            return None, None
        xr, k = memory
        if k > self.horizon:
            return None, None
        q = _locate(self.controller.abstraction.X, xr)
        if q is None:
            return None, None
        ps = self.controller.allowed_inputs(q, k)
        if ps.size == 0:
            return None, None
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            p = int(ps[rng.integers(ps.size)])
        elif pick == "center":
            p = int(ps[0])
        else:
            raise ValueError("pick must be 'center' or 'random'")
        return self.inputs[p].copy(), p

    def update(self, memory, u_a, x_c_next=None):
        """Next memory: the reduced model's successor under the applied input point ``u_a``
        (its index, the second value of :meth:`choose`, as ``u_a`` of
        :meth:`ddma.core.RefinedController.update`) and the next step. The plant is not read."""
        xr, k = memory
        p = int(u_a)
        if not 0 <= p < len(self.inputs):
            raise IndexError(f"u_a must index an input point (0..{len(self.inputs) - 1})")
        return (self.model.step(xr, self.inputs[p]), k + 1)


@dataclass(eq=False)
class StateFeedbackHorizonController:
    """Finite-horizon controller on a grid of the full plant that measures the plant state at
    every step ([reissig2017feedback] Thm. VI.3 with a step counter). Memory is the step
    ``k``; same methods as :class:`ReducedModelController`."""

    controller: Any
    inputs: np.ndarray
    guarantee: Guarantee
    measures_plant: bool = field(default=True, init=False)

    @property
    def horizon(self) -> int:
        """Horizon N in steps."""
        return self.controller.horizon

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0``: its cell is in the winning set at step 0."""
        x0 = np.atleast_2d(np.asarray(x0, float))
        X = self.controller.abstraction.X
        out = np.zeros(x0.shape[0], bool)
        inside = X.contains(x0)
        if inside.any():
            idx = np.ravel_multi_index(tuple(X.locate(x0[inside]).T), X.shape)
            out[inside] = self.controller.domains[0][idx]
        return out

    def start(self, x0):
        """Memory 0, or None when ``x0`` is not certified."""
        return 0 if self.certified(x0)[0] else None

    def choose(self, x_c, memory=None, pick: str = "center", rng=None):
        """``(u, p)`` at the measured plant state ``x_c`` and step ``memory``."""
        if memory is None or memory > self.horizon:
            return None, None
        q = _locate(self.controller.abstraction.X, x_c)
        if q is None:
            return None, None
        ps = self.controller.allowed_inputs(q, memory)
        if ps.size == 0:
            return None, None
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            p = int(ps[rng.integers(ps.size)])
        elif pick == "center":
            p = int(ps[0])
        else:
            raise ValueError("pick must be 'center' or 'random'")
        return self.inputs[p].copy(), p

    def update(self, memory, u=None, x_c_next=None):
        """Next step."""
        return memory + 1


@dataclass(eq=False)
class ReducedControlResult:
    """What :func:`control_through_reduction` and :func:`full_state_horizon` return.

    - ``controller``: a :class:`ReducedModelController` or
      :class:`StateFeedbackHorizonController`;
    - ``abstraction``: the grid abstraction it was synthesised on; ``grid_box``: its box;
    - ``model``: the :class:`ReducedModel` (None for the full-state route);
    - ``error``: ``(lo, hi)`` the per-step error range (zeros for the full-state route);
    - ``guarantee``: the controller's guarantee.
    """

    controller: Any
    abstraction: Any
    grid_box: Box
    model: Any
    error: tuple
    guarantee: Guarantee
    info: dict = field(default_factory=dict)

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0`` (see the controller)."""
        return self.controller.certified(x0)

    def controller_object(self):
        """The controller (the harness's controller-provider capability)."""
        return self.controller

    def as_abstraction(self):
        """The record view of a reduction route (:func:`control_through_reduction`,
        :func:`control_through_reduction_measured`): a family of two
        :class:`ddma.core.Abstraction` records.

        1. **Reduction step** (:func:`reduction_record`): the plant and the reduced model, both
           with a step counter up to the horizon, related by an alternating simulation (reduced
           model on the left) whose output condition is the per-step error range
           :math:`y_k - \\hat y_k \\in [e^-(k), e^+(k)]` (``AtStep(Deviation())`` with a
           ``PerStep`` precision).
        2. **Grid step**: the grid of the reduced model, a feedback refinement of the reduced
           model on the grid's box ([reissig2017feedback], Def. V.2;
           :meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`).

        The controller's own guarantee (:attr:`guarantee`: no measurement after step 0 for
        R-0036, the input constraint for R-0038) rests on R-0036 / R-0038, Theorem 1, and is
        not implied by the two relations alone (see :mod:`ddma.core.system.stepcount`). Not
        available for the full-state route (no reduced model; it has its own grid record).

        The two steps share the reduced model with the same output :math:`\\hat C \\hat x +`
        ``y_offset``; step 1 adds the step counter and the start set :math:`M X_0 + m`, so
        chaining them forgets the counter (a run of :math:`T^N` read without :math:`k` is a run
        of the model) [elementary].

        :func:`ddma.core.compose` does not chain the two records: their middle systems differ
        (step counter, start set, grid box), and the rule "alternating simulation, then
        feedback refinement" in its first form (R-0054, Theorem B) is stated for a
        non-blocking abstract controller and one metric precision. R-0057 (new, reviewed)
        extends it to controllers that stop (here at the horizon), to a per-step error range
        as output condition and to a middle system cut to the grid's box and carrying a step
        counter, with the conclusion of R-0036 / R-0038, Theorem 1. The records are not
        changed to match, so the controller's guarantee keeps citing R-0036 / R-0038,
        Theorem 1 directly (checked in the final pass, FP-6)."""
        from ..core import NoRecord, restrict, with_output

        if self.model is None:
            raise ValueError("the full-state route has no reduction step")
        if self.info.get("reading_error") is not None:
            return NoRecord(
                "reading_error",
                "the controller reads the plant with an error (R-0083); the reduction record "
                "with the reading in its interface and start set is not built yet",
            )
        step1 = reduction_record(self)
        m = self.model
        p = m.plant.C.shape[0]
        Y = Box(np.full(p, -np.inf), np.full(p, np.inf))
        s = with_output(m.system, Y, m.output)
        reduced = restrict(s, Box(self.grid_box.lo, self.grid_box.hi), allow_larger=True)
        return (step1, self.abstraction.as_abstraction(reduced))


class MeasuringInterface:
    """The measuring interface of R-0038 as a core interface: abstract input :math:`\\hat u`
    at the pair :math:`(x, \\hat x)` is answered by the plant input
    :math:`R \\hat u + Q \\hat x + K (x - P \\hat x - p_0)` (:class:`Interface`; the form of
    [girard2009hierarchical], Thm. 2, in discrete time). States arrive with their step
    counter, ``(k, x)``."""

    name = "measuring_interface"

    def __init__(self, interface: Interface):
        self.interface = interface

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one plant input for ``u_a`` at the related pair (states with or without step
        counter)."""
        x = x_c[1] if isinstance(x_c, tuple) else x_c
        xh = x_a[1] if isinstance(x_a, tuple) else x_a
        return self.interface.input(u_a, xh, x)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        i = self.interface
        return {
            "type": "interface",
            "name": self.name,
            "K": i.K.tolist(),
            "Q": i.Q.tolist(),
            "R": i.R.tolist(),
            "P": i.P.tolist(),
            "p0": i.p0.tolist(),
        }


def reduction_record(result):
    """The reduction step of :meth:`ReducedControlResult.as_abstraction` (R-0036, R-0038).

    Concrete side: the plant with initial states ``X0`` and a step counter up to the horizon
    :math:`N` (:func:`ddma.core.with_step_counter`); with the measuring interface its input set
    is :math:`\\mathbb R^m`, because the interface's input is kept in ``U`` by the abstract
    controller (R-0038, admissibility of the cell-input pairs), not by the relation. Abstract
    side: the reduced model with initial states :math:`\\pi(X_0) = M X_0 + m` (a zonotope),
    output :math:`\\hat C \\hat x + \\hat d`, inputs ``U``, the same step counter. Both
    outputs live in :math:`\\mathbb R^p`.

    Relation (pairs written abstract first, as in `tabuada2009verification` Def. 9.6):
    :math:`R_k = \\{((k, \\hat x), (k, x))\\}` such that a joint run of length
    :math:`k` (plant under the interface, any disturbance in ``W``) ends at
    :math:`(\\hat x, x)`; no computable witness. It is a relation from the reduced model to the
    plant (the reduced model is alternatingly simulated by the plant), output condition
    ``AtStep(Deviation())`` and precision the
    per-step error range :math:`[e^-(k), e^+(k)]` of R-0036, Prop. 4 (R-0038, Prop. 3 with the
    interface): condition 1 by the pairing, condition 2 by (EB_N), condition 3 by extending the
    joint run with the interface's input, nothing at :math:`k = N` (no enabled input)
    [elementary, ddma's reading]. The plant's disturbance set is the box ``W`` the error
    range was computed for."""
    from ..core import (
        AtStep,
        Deviation,
        ErrorRange,
        Method,
        PerStep,
        Precision,
        Relation,
        RelationHolds,
        SameInput,
        Uncertainty,
        Zonotope,
        with_output,
        with_step_counter,
    )
    from ..core.guarantee.abstractions import Abstraction

    model, info = result.model, result.info
    X0 = _box(info["X0"], model.plant.A.shape[0], "X0")
    U = info["U"]
    N = int(info["steps"])
    itf = info.get("interface")
    plant = model.plant
    p = plant.C.shape[0]
    Y = Box(np.full(p, -np.inf), np.full(p, np.inf))
    conc = dataclasses.replace(with_output(plant, Y, plant.output_map), initial=X0)
    W = info.get("W")
    if W is not None and plant.E.shape[1]:
        conc = dataclasses.replace(conc, disturbance=Uncertainty(support=W))
    if itf is not None:
        m_in = plant.B.shape[1]
        conc = dataclasses.replace(
            conc, input_space=Box(np.full(m_in, -np.inf), np.full(m_in, np.inf))
        )
    else:  # same input: the plant answers every abstract input in U with itself
        conc = dataclasses.replace(conc, input_space=U)
    c0 = 0.5 * (X0.lo + X0.hi)
    r0 = 0.5 * (X0.hi - X0.lo)
    pi0 = Zonotope(model.M @ c0 + model.m, model.M * r0)
    red = dataclasses.replace(
        with_output(model.system, Y, model.output), initial=pi0, input_space=U
    )
    elo, ehi = result.error
    prec = Precision(PerStep(tuple(ErrorRange(elo[k], ehi[k]) for k in range(N + 1))))
    rel = Relation(
        "alternating_simulation",
        left="abstract",
        output_match=AtStep(Deviation()),
        precision=prec,
        witness=None,
        interface=SameInput() if itf is None else MeasuringInterface(itf),
    )
    rid = "R-0036" if itf is None else "R-0038"
    g = Guarantee(
        RelationHolds(rel),
        sources=(
            Citation(
                "tabuada2009verification",
                "Def. 9.6, metric condition replaced by a per-step one-sided error range (ddma)",
            ),
        ),
        results=(rid,),
        depends_on=(info["error_guarantee"],),
        note=f"joint-run relation up to the horizon, per-step error range ({rid}, "
        + ("Proposition 4" if itf is None else "Proposition 3")
        + ") [elementary]; the controller's no-measurement / input-constraint guarantee is "
        f"{rid}, Theorem 1, not this relation alone",
    )
    method = Method(
        "ddma.reduced_control.reduction",
        parameters={"order": int(model.order), "horizon": N, "reduction": model.method,
                    "interface": "same input" if itf is None else "measuring (R-0038)"},
    )  # fmt: skip
    return Abstraction(with_step_counter(conc, N), with_step_counter(red, N), rel, (g,), method)


def control_through_reduction(
    plant,
    X0,
    U,
    W,
    safe_output,
    steps: int,
    *,
    order: int | None = None,
    cells,
    inputs,
    u_ref=None,
    w_ref=None,
    grid_margin: float = 0.05,
    model: ReducedModel | None = None,
) -> ReducedControlResult:
    """Finite-horizon output safety through a reduced model (R-0036): reduce by
    :func:`balanced_reduction` (reference: the centres of ``U`` and ``W`` by default), compute
    :func:`error_range`, grid the reduced model on the box hull of its states reachable in
    ``steps`` steps from the paired ``X0`` (enlarged by ``grid_margin`` of its width per side),
    shrink the safe output box step by step, run :func:`ddma.safety_horizon` and return the
    :class:`ReducedModelController`. ``cells``: cells per reduced axis; ``inputs``: the
    input points (p, m), all in ``U``. ``model``: another reduced model of ``plant``, for example
    from :func:`projected_reduction`, in place of ``order`` and the references."""
    if model is not None and (u_ref is not None or w_ref is not None):
        raise ValueError("the references belong to the model that is given")
    from ..synthesis.controllers import safety_horizon

    _check_plant(plant)
    n, mu = plant.B.shape
    U = _box(U, mu, "U")
    inputs = np.atleast_2d(np.asarray(inputs, float))
    if inputs.shape[1] != mu or not np.all(U.contains(inputs)):
        raise ValueError("the input points must lie in U")
    if u_ref is None:
        u_ref = 0.5 * (U.lo + U.hi)
    if plant.E.shape[1]:
        if W is None:
            raise ValueError("the plant has a disturbance: give the box W")
        W = _box(W, plant.E.shape[1], "W")
        if w_ref is None:
            w_ref = 0.5 * (W.lo + W.hi)
    if model is None:
        if order is None:
            raise ValueError("give the order of the balanced truncation, or a model")
        model = balanced_reduction(plant, order, u_ref, w_ref)
    elif model.plant is not plant:
        raise ValueError("the model reduces another plant")
    elif order is not None and order != model.order:
        raise ValueError("order differs from the order of the model")
    elo, ehi = error_range(model, X0, U, W, steps=steps)
    s = model.system
    rlo, rhi = state_range(s.A, s.B, s.c, X0, U, steps=steps, M=model.M, m=model.m)
    Xr = _grid_box(rlo, rhi, grid_margin)
    abst = build_reduced_abstraction(model, Xr, cells, inputs)
    masks = output_masks(abst, s.C, model.y_offset, safe_output, elo, ehi)
    hc = safety_horizon(abst, masks)
    err = Guarantee(
        ErrorBound(
            metric="y_k - y_hat_k in [lo(k), hi(k)] for k <= horizon, every disturbance in W",
            value=float(np.max(np.maximum(-elo, ehi))),
        ),
        sources=(Citation("leguernic2010reachability", "Props. 1-2 (form of eq. (9))"),),
        results=("R-0036",),
        note="exact per-step error range with the disturbance acting on the plant only "
        "(R-0036, Proposition 4), widened by a rounding margin",
    )
    g = Guarantee(
        SpecificationSatisfied(SPEC),
        sources=(REISSIG,),
        results=("R-0036",),
        depends_on=(err, abst.guarantee),
        note="reduced model as controller memory (plant read once, never measured again), "
        "specification shrunk by the per-step error range, finite-horizon safety on a grid of "
        "the reduced model (R-0036, Theorems 1-2; elementary: the no-measurement, discrete-time "
        "case of the Girard-Pappas 2009 scheme, which measures the plant through an interface)",
    )
    ctrl = ReducedModelController(model, hc, inputs, g, start_set=_box(X0, plant.A.shape[0], "X0"))
    return ReducedControlResult(
        ctrl,
        abst,
        Xr,
        model,
        (elo, ehi),
        g,
        info={
            "order": model.order,
            "hsv": None if model.truncation is None else model.truncation.hsv,
            "cells": cells,
            "X0": X0,
            "U": U,
            "W": W,
            "steps": int(steps),
            "error_guarantee": err,
        },
    )


def full_state_horizon(
    plant, X0, U, W, safe_output, steps: int, *, cells, inputs, grid_margin: float = 0.05
) -> ReducedControlResult:
    """Finite-horizon output safety on a grid of the full plant with state feedback: box images
    of :math:`A x + B u + c + E W` from the bounded-derivative cones with the exact Jacobian
    ([makdesi2023thesis] Sec. 3.1.2, :class:`ddma.methods.jacobian_image.JacobianBoundImage`; the
    disturbance as an additive box), grid on the box hull of the states reachable in ``steps``
    steps from ``X0`` (enlarged by ``grid_margin``), :func:`ddma.safety_horizon`, and a
    :class:`StateFeedbackHorizonController` (feedback refinement, [reissig2017feedback]
    Thm. VI.3)."""
    from ..synthesis.controllers import safety_horizon
    from .jacobian_image import build_jacobian_bound_abstraction

    _check_plant(plant)
    n, mu = plant.B.shape
    U = _box(U, mu, "U")
    inputs = np.atleast_2d(np.asarray(inputs, float))
    if inputs.shape[1] != mu or not np.all(U.contains(inputs)):
        raise ValueError("the input points must lie in U")
    E = plant.E
    if E.shape[1]:
        W = _box(W, E.shape[1], "W")
        wc, wr = 0.5 * (W.lo + W.hi), 0.5 * (W.hi - W.lo)
        c = plant.c + E @ wc
        wrad = np.abs(E) @ wr
    else:
        c, wrad = plant.c, np.zeros(n)
    lo, hi = state_range(
        plant.A, plant.B, plant.c, X0, U, steps=steps, E=E if E.shape[1] else None, W=W
    )
    Xg = _grid_box(lo, hi, grid_margin)
    img = _linear_image(
        plant.A, plant.B, c, -wrad, wrad, origin="exact Jacobian of the linear plant"
    )
    abst = build_jacobian_bound_abstraction(img, Xg, inputs, cells)
    masks = output_masks(abst, plant.C, np.zeros(plant.C.shape[0]), safe_output, steps=steps)
    hc = safety_horizon(abst, masks)
    g = Guarantee(
        SpecificationSatisfied(SPEC),
        sources=(REISSIG,),
        depends_on=(abst.guarantee,),
        note="finite-horizon safety on a grid of the full plant, state measured at every step "
        "(feedback refinement; backward recursion, R-0036 Theorem 2 with the identity model "
        "[elementary])",
    )
    ctrl = StateFeedbackHorizonController(hc, inputs, g)
    zero = np.zeros((int(steps) + 1, plant.C.shape[0]))
    return ReducedControlResult(ctrl, abst, Xg, None, (zero, zero), g, info={"cells": cells})


# ----------------------------------------------------------------- measuring interface (R-0038)

#: the measuring interface of [girard2009hierarchical], Thm. 2 (continuous time, no disturbance)
GP09_INTERFACE = Citation("girard2009hierarchical", "Thm. 2 (interface u = R v + Q z + K(x - P z))")


def lqr_gain(plant, weight: float = 10.0, input_weight: float = 1.0) -> np.ndarray:
    """Discrete-time LQR gain :math:`K` (``u = K x``) of the plant for the cost
    :math:`\\sum_k` ``weight`` :math:`\\|C x_k\\|^2 +` ``input_weight`` :math:`\\|u_k\\|^2`
    (plus :math:`10^{-6} \\|x_k\\|^2` so that the Riccati equation has a stabilising solution).
    A design choice for the interface of R-0038; any gain gives a valid (exact) range."""
    import scipy.linalg as la

    _check_plant(plant)
    A, B, C = plant.A, plant.B, plant.C
    n, m = B.shape
    Qx = float(weight) * C.T @ C + 1e-6 * np.eye(n)
    Ru = float(input_weight) * np.eye(m)
    X = la.solve_discrete_are(A, B, Qx, Ru)
    return -np.linalg.solve(B.T @ X @ B + Ru, B.T @ X @ A)


@dataclass(frozen=True, eq=False)
class Interface:
    """The measuring interface of R-0038 (form of [girard2009hierarchical], Thm. 2):
    :math:`u = R \\hat u + Q \\hat x + K (x - P \\hat x - p_0)`.

    ``K`` (m, n), ``Q`` (m, r), ``R`` (m, m_a), ``P`` (n, r), ``p0`` (n,). No matching condition
    is assumed: the mismatch enters the exact ranges of :func:`interface_ranges`."""

    K: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    P: np.ndarray
    p0: np.ndarray

    def error(self, x, x_hat) -> np.ndarray:
        """:math:`e = x - P \\hat x - p_0`."""
        return np.asarray(x, float) - self.P @ np.asarray(x_hat, float) - self.p0

    def input(self, u_hat, x_hat, x) -> np.ndarray:
        """The plant input :math:`R \\hat u + Q \\hat x + K e`."""
        return (
            self.R @ np.atleast_1d(np.asarray(u_hat, float))
            + self.Q @ np.asarray(x_hat, float)
            + self.K @ self.error(x, x_hat)
        )


def _lifting(model: ReducedModel) -> np.ndarray:
    """The lifting basis :math:`P` of a reduced model: ``reference["P"]`` when the model
    gives one (e.g. :func:`ddma.methods.hierarchical_control.invariant_reduction`), else the
    truncation's :math:`V`."""
    ref = model.reference or {}
    if "P" in ref:
        return np.asarray(ref["P"], float).copy()
    return model.truncation.V.copy()


def balanced_interface(model: ReducedModel, K, Q=None) -> Interface:
    """The interface of R-0038 for a reduced model in deviation coordinates: :math:`P` the
    lifting basis (:math:`V` of a :func:`balanced_reduction` model, ``reference["P"]`` of
    another one), :math:`p_0 = x_s` (the reference steady state), :math:`R = I`, :math:`Q` = 0
    unless given."""
    plant = model.plant
    n, m = plant.B.shape
    r = model.order
    K = np.asarray(K, float).reshape(m, n)
    Q = np.zeros((m, r)) if Q is None else np.asarray(Q, float).reshape(m, r)
    return Interface(K, Q, np.eye(m), _lifting(model), model.reference["x_s"].copy())


def _affine_range(A, B, c, M, m, X0: Box, U: Box, E, W, L, ell, steps: int):
    """Exact range of :math:`L z_k + \\ell`, :math:`k \\le` ``steps``, for
    :math:`z^+ = A z + B u + E w + c`, :math:`z_0 = M x_0 + m` over :math:`x_0 \\in X_0` and
    input and disturbance sequences in the boxes ``U``, ``W`` (R-0038, Proposition 3; the form
    of R-0036, Proposition 4), widened by the rounding margin :data:`ROUND`."""
    x0c, x0r = 0.5 * (X0.lo + X0.hi), 0.5 * (X0.hi - X0.lo)
    uc, ur = 0.5 * (U.lo + U.hi), 0.5 * (U.hi - U.lo)
    has_w = E is not None and E.shape[1] > 0
    if has_w:
        wc, wr = 0.5 * (W.lo + W.hi), 0.5 * (W.hi - W.lo)
    N = int(steps)
    p = L.shape[0]
    lo, hi = np.zeros((N + 1, p)), np.zeros((N + 1, p))
    sc, sr, smag = np.zeros(p), np.zeros(p), np.zeros(p)
    LP, LP_prev = L.copy(), None  # L A^k, L A^{k-1}
    abs_pad = 1e-12 if np.any(L) else 0.0  # a zero map (K = 0) has the exact range {0}
    for k in range(N + 1):
        if k > 0:
            Gu, Gc = LP_prev @ B, LP_prev @ c
            sc += Gu @ uc + Gc
            sr += np.abs(Gu) @ ur
            smag += np.abs(Gu) @ np.abs(uc) + np.abs(Gc)
            if has_w:
                Gw = LP_prev @ E
                sc += Gw @ wc
                sr += np.abs(Gw) @ wr
                smag += np.abs(Gw) @ np.abs(wc)
        G0 = LP @ M
        centre = G0 @ x0c + LP @ m + sc + ell
        rad = np.abs(G0) @ x0r + sr
        mag = np.abs(G0) @ np.abs(x0c) + np.abs(LP @ m) + smag + np.abs(ell)
        pad = ROUND * (mag + rad) + abs_pad
        lo[k], hi[k] = centre - rad - pad, centre + rad + pad
        LP_prev, LP = LP, LP @ A
    return lo, hi


def interface_ranges(
    model: ReducedModel, interface: Interface, X0, U_hat, W=None, *, steps: int, V=None
):
    """Exact per-step ranges along the joint runs of R-0038 (plant under the measuring
    interface, reduced model driven by abstract inputs in ``U_hat``, disturbances in ``W``,
    :math:`x_0 \\in X_0` paired by ``model.pair``), Proposition 3:

    - ``"error"``: :math:`y_k - \\hat y_k`, (steps + 1, p) each (hypothesis (EB_N));
    - ``"feedback"``: :math:`K e_k`, (steps + 1, m) each (hypothesis (IB_N); only rows
      :math:`k < N` are used);
    - ``"reduced"``: the reduced state :math:`\\hat x_k`, (steps + 1, r) each (to place the grid).

    Each value is ``(lo, hi)``, widened by :data:`ROUND`. With ``K = 0``, ``Q = 0``, ``R = I``
    and ``U_hat = U`` the error range equals :func:`error_range` (R-0038, Proposition 4 (a)).

    ``V``: a box of reading errors (new, reviewed, R-0083). The controller reads
    :math:`x_k + v_k` with :math:`v_k \\in V` in place of :math:`x_k`, also at the start
    (:math:`\\hat x_0 = M (x_0 + v^s) + m`), so the plant input gains :math:`K v_k`. The error
    :math:`v_k` enters the joint run as a second disturbance through :math:`B K` (plant rows)
    and the start through :math:`(M, -P M) v^s` (:math:`v^s` the start reading's error, taken
    independent of the step readings: the ranges are exact under that model and contain the
    values when the same reading is used twice). ``"feedback"`` becomes the range of
    :math:`K e_k + K v_k`, the sum of the two ranges (:math:`v_k` does not act on
    :math:`e_k`)."""
    plant, red = model.plant, model.system
    _check_plant(plant)
    n, m_u = plant.B.shape
    r = model.order
    X0 = _box(X0, n, "X0")
    m_a = interface.R.shape[1]
    U_hat = _box(U_hat, m_a, "U_hat")
    n_w = plant.E.shape[1]
    if n_w:
        if W is None:
            raise ValueError("the plant has a disturbance: give the box W")
        W = _box(W, n_w, "W")
    A, B, C, E, c = plant.A, plant.B, plant.C, plant.E, plant.c
    Ah, Bh, Ch, ch = red.A, red.B, red.C, red.c
    K, Q, R, P, p0 = interface.K, interface.Q, interface.R, interface.P, interface.p0
    Az = np.block([[Ah, np.zeros((r, n))], [A @ P + B @ Q - P @ Ah, A + B @ K]])
    Bz = np.vstack([Bh, B @ R - P @ Bh])
    Ez = np.vstack([np.zeros((r, n_w)), E])
    cz = np.concatenate([ch, A @ p0 + c - P @ ch - p0])
    Mz = np.vstack([model.M, np.eye(n) - P @ model.M])
    mz = np.concatenate([model.m, -P @ model.m - p0])
    Ly = np.hstack([C @ P - Ch, C])
    ly = C @ p0 - model.y_offset
    LK = np.hstack([np.zeros((m_u, r)), K])
    Lr = np.hstack([np.eye(r), np.zeros((r, n))])
    kv = None
    if V is not None:  # reading errors (R-0083): a second disturbance and a start term
        V = _box(V, n, "V")
        Ez = np.hstack([Ez, np.vstack([np.zeros((r, n)), B @ K])])
        W = V if not n_w else Box(np.concatenate([W.lo, V.lo]), np.concatenate([W.hi, V.hi]))
        Mz = np.hstack([Mz, np.vstack([model.M, -P @ model.M])])
        X0 = Box(np.concatenate([X0.lo, V.lo]), np.concatenate([X0.hi, V.hi]))
        vc, vr = 0.5 * (V.lo + V.hi), 0.5 * (V.hi - V.lo)
        kc, kr = K @ vc, np.abs(K) @ vr
        kpad = ROUND * (np.abs(K) @ np.abs(vc) + kr)
        kv = (kc - kr - kpad, kc + kr + kpad)
    args = (Az, Bz, cz, Mz, mz, X0, U_hat, Ez, W)
    fb = _affine_range(*args, LK, np.zeros(m_u), steps)
    if kv is not None:
        fb = (fb[0] + kv[0], fb[1] + kv[1])
    return {
        "error": _affine_range(*args, Ly, ly, steps),
        "feedback": fb,
        "reduced": _affine_range(*args, Lr, np.zeros(r), steps),
    }


def restrict_to_input_margin(abstraction, interface: Interface, inputs, U: Box, g_lo, g_hi):
    """Disable the cell-input pairs that violate condition (E) of R-0038, Theorem 2: keep
    :math:`(q, p)` only if :math:`R \\hat u_p + Q [c_q] + [\\bar g^-, \\bar g^+] \\subseteq U`, with
    :math:`\\bar g^\\pm` the extremes of ``g_lo``, ``g_hi`` over the steps given. In place;
    returns the boolean (n_q, n_p) mask that was applied."""
    X = abstraction.X
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    ctr, rad = 0.5 * (lo + hi), 0.5 * (hi - lo)
    Q = interface.Q
    qc, qr = ctr @ Q.T, rad @ np.abs(Q).T  # (n_q, m)
    Ru = np.atleast_2d(np.asarray(inputs, float)) @ interface.R.T  # (n_p, m)
    gl = np.min(np.asarray(g_lo, float), axis=0) if np.size(g_lo) else 0.0
    gh = np.max(np.asarray(g_hi, float), axis=0) if np.size(g_hi) else 0.0
    ulo = Ru[None, :, :] + (qc - qr)[:, None, :] + gl
    uhi = Ru[None, :, :] + (qc + qr)[:, None, :] + gh
    ok = np.all((ulo >= U.lo) & (uhi <= U.hi), axis=2)
    abstraction.enabled &= ok
    return ok


@dataclass(eq=False)
class MeasuredReducedModelController:
    """The refined controller of R-0038, Theorem 1: the reduced model runs as memory (driven by
    the abstract inputs), the plant state is measured at every step and the applied input is
    the interface's :math:`R \\hat u + Q \\hat x + K (x - P \\hat x - p_0)`. Memory
    ``(x_hat, k)``; same methods as :class:`ReducedModelController`, but :meth:`choose` needs the
    measured plant state."""

    model: ReducedModel
    interface: Interface
    controller: Any
    inputs: np.ndarray
    guarantee: Guarantee
    reading_error: Any = None  # a Box V when the plant state is read with an error (R-0083)
    start_set: Any = None  # the box X0 the ranges were computed for (None: not checked)
    measures_plant: bool = field(default=True, init=False)

    @property
    def horizon(self) -> int:
        """Horizon N in steps."""
        return self.controller.horizon

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0``, the true initial states (R-0038, Corollary 3). With a
        reading error :math:`V`: every cell that meets the box hull of
        :math:`M (x_0 + V) + m` (the starts of all readings of :math:`x_0`, padded by the
        rounding margin) lies in the winning set at step 0 (R-0083); ``x0`` must lie in the
        start set ``X0``."""
        if self.reading_error is None:
            return ReducedModelController.certified(self, x0)
        x0 = np.atleast_2d(np.asarray(x0, float))
        V = self.reading_error
        M = self.model.M
        c = self.model.pair(x0 + 0.5 * (V.lo + V.hi))
        r = np.abs(M) @ (0.5 * (V.hi - V.lo))
        pad = ROUND * (np.abs(c) + r) + 1e-12  # pair(y0) is computed on another rounding path
        lo, hi = c - r - pad, c + r + pad
        X = self.controller.abstraction.X
        D = self.controller.domains[0].reshape(X.shape)
        out = np.zeros(len(x0), bool)
        inside = X.contains(lo) & X.contains(hi) & _in_start_set(self.start_set, x0)
        if inside.any():
            ilo, ihi = X.locate(lo[inside]), X.locate(hi[inside])
            for t, a, b in zip(np.flatnonzero(inside), ilo, ihi):
                out[t] = bool(D[tuple(slice(i, j + 1) for i, j in zip(a, b))].all())
        return out

    def start(self, x0):
        """First memory ``(x_hat_0, 0)`` from the (first) reading ``x0``, or None when its
        cell is not winning at step 0."""
        if self.reading_error is None:
            return ReducedModelController.start(self, x0)
        y0 = np.asarray(x0, float).ravel()
        xr = self.model.pair(y0)
        q = _locate(self.controller.abstraction.X, xr)
        if q is None or not self.controller.domains[0][q]:
            return None  # (the start set is checked on true states by certified, not here)
        return (xr, 0)

    def choose(self, x_c, memory=None, pick: str = "center", rng=None):
        """``(u, p)``: the plant input from the interface at the measured state ``x_c`` and the
        index of the abstract input point; ``(None, None)`` outside the domain."""
        u_hat, p = ReducedModelController.choose(self, None, memory, pick=pick, rng=rng)
        if u_hat is None:
            return None, None
        return self.interface.input(u_hat, memory[0], np.asarray(x_c, float)), p

    def update(self, memory, u_a, x_c_next=None):
        """Next memory: the reduced model's successor under the abstract input point of index
        ``u_a``."""
        return ReducedModelController.update(self, memory, u_a, x_c_next)


def control_through_reduction_measured(
    plant,
    X0,
    U,
    W,
    safe_output,
    steps: int,
    *,
    order: int,
    cells,
    inputs,
    K=None,
    lqr_weight: float = 10.0,
    Q=None,
    u_ref=None,
    w_ref=None,
    grid_margin: float = 0.05,
    model: ReducedModel | None = None,
    reading_error=None,
) -> ReducedControlResult:
    """Finite-horizon output safety through a reduced model with a measuring interface
    (R-0038): reduce by :func:`balanced_reduction` (or take ``model``, a
    :class:`ReducedModel` of ``plant`` of that ``order``, e.g. the invariant-subspace
    abstraction of :func:`ddma.methods.hierarchical_control.invariant_reduction`), build the
    interface (:func:`balanced_interface`; gain ``K`` or :func:`lqr_gain` with ``lqr_weight``),
    compute
    the exact per-step ranges of the output error and of the feedback part of the input
    (:func:`interface_ranges`, abstract inputs in ``U``), grid the reduced model on the box hull
    of its reachable states, disable the pairs whose input could leave ``U``
    (:func:`restrict_to_input_margin`), shrink the safe output box step by step, run
    :func:`ddma.safety_horizon` and return a :class:`MeasuredReducedModelController`. With
    ``K = 0`` the result is that of :func:`control_through_reduction` (R-0038, Prop. 4 (a)).

    ``inputs``: the abstract input points (p, m), all in ``U``, or a number of points per input
    axis (a product grid for several inputs), placed evenly in the part of ``U`` that the
    feedback leaves,
    :math:`[\\max(U^-, U^- - \\min_k g^-(k)),\\ \\min(U^+, U^+ - \\max_k g^+(k))]` (inside
    ``U``, for which the ranges are computed), so that no point is disabled by the margin alone.

    ``reading_error``: a box :math:`V` (dimension of the plant state) when the controller reads
    the plant state with an error, :math:`x_k + v_k`, :math:`v_k \\in V`, at every step and at
    the start (new, reviewed, R-0083): the ranges take the error in
    (:func:`interface_ranges` with ``V``), the grid is placed for starts read in
    :math:`X_0 + V`, and the controller certifies a true initial state only when every
    reading of it starts in a winning cell (:meth:`MeasuredReducedModelController.certified`).
    None (default): the exact state is read, as in R-0038."""
    from ..synthesis.controllers import safety_horizon

    _check_plant(plant)
    n, mu = plant.B.shape
    U = _box(U, mu, "U")
    n_points = None
    if np.ndim(inputs) == 0:
        n_points = int(inputs)
    else:
        inputs = np.atleast_2d(np.asarray(inputs, float))
        if inputs.shape[1] != mu or not np.all(U.contains(inputs)):
            raise ValueError("the input points must lie in U")
    if u_ref is None:
        u_ref = 0.5 * (U.lo + U.hi)
    if plant.E.shape[1]:
        if W is None:
            raise ValueError("the plant has a disturbance: give the box W")
        W = _box(W, plant.E.shape[1], "W")
        if w_ref is None:
            w_ref = 0.5 * (W.lo + W.hi)
    if model is None:
        model = balanced_reduction(plant, order, u_ref, w_ref)
    elif model.plant is not plant or model.order != int(order):
        raise ValueError("model must be a ReducedModel of this plant with this order")
    if K is None:
        K = lqr_gain(plant, lqr_weight)
    itf = balanced_interface(model, K, Q)
    V = None
    if reading_error is not None:
        V = _box(reading_error, n, "reading_error")
    rg = interface_ranges(model, itf, X0, U, W, steps=steps, V=V)
    elo, ehi = rg["error"]
    glo, ghi = rg["feedback"]
    N = int(steps)
    if n_points is not None:  # evenly spaced in the part of U left after the feedback margin
        # clamped to U: the ranges were computed for abstract inputs in U
        # (per input axis; a product grid for several inputs)
        lo_u = np.maximum(U.lo, U.lo - (glo[:N].min(axis=0) if N else 0.0))
        hi_u = np.minimum(U.hi, U.hi - (ghi[:N].max(axis=0) if N else 0.0))
        if np.any(lo_u > hi_u):
            raise ValueError("the feedback margin leaves no room in U: use a smaller gain")
        axes = [np.linspace(a, b, n_points) for a, b in zip(lo_u, hi_u)]
        grids = np.meshgrid(*axes, indexing="ij")
        inputs = np.stack([g.ravel() for g in grids], axis=1)
    s = model.system  # grid placement as in control_through_reduction (not a soundness step)
    X0b = _box(X0, n, "X0")
    X0r = X0b if V is None else Box(X0b.lo + V.lo, X0b.hi + V.hi)  # starts are read in X0 + V
    rlo, rhi = state_range(s.A, s.B, s.c, X0r, U, steps=steps, M=model.M, m=model.m)
    Xr = _grid_box(rlo, rhi, grid_margin)
    abst = build_reduced_abstraction(model, Xr, cells, inputs)
    restrict_to_input_margin(abst, itf, inputs, U, glo[:N], ghi[:N])
    masks = output_masks(abst, s.C, model.y_offset, safe_output, elo, ehi)
    hc = safety_horizon(abst, masks)
    err = Guarantee(
        ErrorBound(
            metric="y_k - y_hat_k in [lo(k), hi(k)] and K e_k in [g_lo(k), g_hi(k)] for k <= "
            "horizon, plant under the measuring interface, every disturbance in W",
            value=float(np.max(np.maximum(-elo, ehi))),
        ),
        sources=(Citation("leguernic2010reachability", "Props. 1-2 (form of eq. (9))"),),
        results=("R-0038",),
        note="exact per-step ranges of the output error and of the interface's feedback part "
        "(R-0038, Proposition 3), widened by a rounding margin",
    )
    results = ("R-0038",) if V is None else ("R-0038", "R-0083")
    if V is not None:
        err = dataclasses.replace(
            err,
            results=results,
            note=err.note + "; the reading error V enters as a second disturbance through B K "
            "and at the start (R-0083, new, reviewed)",
        )
    g = Guarantee(
        SpecificationSatisfied(SPEC),
        sources=(REISSIG, GP09_INTERFACE),
        results=results,
        depends_on=(err, abst.guarantee),
        note="reduced model as controller memory, plant state measured at every step through the "
        "interface u = u_hat + Q x_hat + K (x - P x_hat - p0); specification shrunk by the "
        "per-step error range, cell-input pairs restricted so that the plant input stays in U, "
        "finite-horizon safety on a grid of the reduced model (R-0038, Theorems 1-2; "
        "elementary: discrete-time form of the Girard-Pappas 2009 interface with exact ranges)",
    )
    if V is not None:
        g = dataclasses.replace(
            g,
            note=g.note + "; the plant state is read with an error in V at every step and at "
            "the start, and a true initial state is certified when every reading of it starts "
            "in a winning cell (R-0083, new, reviewed)",
        )
    ctrl = MeasuredReducedModelController(model, itf, hc, inputs, g, reading_error=V, start_set=X0b)
    return ReducedControlResult(
        ctrl,
        abst,
        Xr,
        model,
        (elo, ehi),
        g,
        info={
            "order": order,
            "hsv": None if model.truncation is None else model.truncation.hsv,
            "reduction": model.method,
            "cells": cells,
            "K": itf.K,
            "feedback_range": (glo, ghi),
            "interface": itf,
            "X0": X0,
            "U": U,
            "W": W,
            "steps": N,
            "error_guarantee": err,
            "reading_error": V,
        },
    )


@dataclass(eq=False)
class MeasuredPlan:
    """Measured reference of R-0038, Proposition 4 (b), for a linear plant: per initial state, a
    linear program for a nominal input plan whose nominal outputs meet the safe box shrunk by the
    exact range of :math:`C e_k` and whose inputs leave room for the feedback
    :math:`K e_k`, with :math:`e^+ = (A + BK) e + E (w - \\bar w)`, :math:`e_0 = 0`. The plant
    input is :math:`u_k = \\hat u_k + K (x_k - \\hat x_k)`, :math:`\\hat x` the nominal state.
    With ``K = 0`` it is the open-loop reference (no measurement).

    The program is solved with every constraint tightened by ``margin`` and the plan is accepted
    only if it satisfies the untightened constraints exactly (no tolerance), so floating-point
    error in the solver cannot certify a state that is not certified."""

    system: Any
    U: Box
    W: Box
    safe: Box
    steps: int
    K: np.ndarray
    guarantee: Any = None
    margin: float = 1e-9

    def __post_init__(self):
        s = self.system
        A, B, C, E, c = s.A, s.B, s.C, s.E, s.c
        n, m = B.shape
        p = C.shape[0]
        N = int(self.steps)
        self.K = np.asarray(self.K, float).reshape(m, n)
        self.measures_plant = bool(np.any(self.K))
        wc, wr = 0.5 * (self.W.lo + self.W.hi), 0.5 * (self.W.hi - self.W.lo)
        self._chat = c + E @ wc
        Acl = A + B @ self.K
        # exact ranges of C e_k and K e_k (centre 0): sums of |L Acl^j E| wr
        self.ry, self.ru = np.zeros((N + 1, p)), np.zeros((N + 1, m))
        PC, PK = C @ np.eye(n), self.K @ np.eye(n)
        for k in range(1, N + 1):
            self.ry[k] = self.ry[k - 1] + np.abs(PC @ E) @ wr
            self.ru[k] = self.ru[k - 1] + np.abs(PK @ E) @ wr
            PC, PK = PC @ Acl, PK @ Acl
        pad = ROUND * (self.ry + 1.0) + 1e-12
        self.ry += pad
        if self.measures_plant:
            self.ru += ROUND * self.ru + 1e-12
        pows = [np.eye(n)]
        for _ in range(N):
            pows.append(A @ pows[-1])
        self.CAk = np.array([C @ pows[k] for k in range(N + 1)])
        self.Gu = np.zeros((N + 1, p, N * m))
        self.const = np.zeros((N + 1, p))
        for k in range(N + 1):
            for j in range(k):
                Pj = C @ pows[k - 1 - j]
                self.Gu[k, :, j * m : (j + 1) * m] = Pj @ B
                self.const[k] += Pj @ self._chat
        self.N, self.m = N, m
        self._cache = {}

    def _solve(self, x0):
        from scipy.optimize import linprog

        key = tuple(np.round(np.asarray(x0, float), 15))
        if key in self._cache:
            return self._cache[key]
        N, m = self.N, self.m
        base = self.CAk @ np.asarray(x0, float) + self.const
        G = self.Gu.reshape(-1, N * m)
        hi = (self.safe.hi[None, :] - self.ry - base).ravel()
        lo = (self.safe.lo[None, :] + self.ry - base).ravel()
        fh, fl = np.isfinite(hi), np.isfinite(lo)
        Aub = np.vstack([G[fh], -G[fl]])
        bub = np.concatenate([hi[fh], -lo[fl]])
        ulo = (self.U.lo[None, :] - self._ru_lo()).ravel()
        uhi = (self.U.hi[None, :] - self._ru_hi()).ravel()
        if N == 0:
            sol = np.zeros((0, m)) if np.all(bub >= 0) else None
        elif np.any(ulo > uhi):
            sol = None
        else:
            span = np.maximum(uhi - ulo, 0.0)
            bounds = list(zip(ulo + np.minimum(self.margin, 0.5 * span),
                              uhi - np.minimum(self.margin, 0.5 * span)))  # fmt: skip
            r = linprog(np.zeros(N * m), A_ub=Aub, b_ub=bub - self.margin, bounds=bounds,
                        method="highs")  # fmt: skip
            sol = None
            if r.status == 0:
                v = np.clip(r.x, ulo, uhi)
                if not np.any(Aub @ v > bub):
                    sol = v.reshape(N, m)
        self._cache[key] = sol
        return sol

    def _ru_lo(self):
        return -self.ru[: self.N]  # lower end of K e_k is -ru (centre 0)

    def _ru_hi(self):
        return self.ru[: self.N]

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0``: the linear program has an accepted plan."""
        return np.array([self._solve(x) is not None for x in np.atleast_2d(x0)])

    def controller_object(self):
        """The controller itself (memory: plan, step, nominal state)."""
        return self

    def start(self, x0):
        """Memory ``(plan, 0, x0)`` or None."""
        plan = self._solve(x0)
        return None if plan is None else (plan, 0, np.asarray(x0, float).copy())

    def choose(self, x_c=None, memory=None, pick="center", rng=None):
        """``(u, k)``: planned input plus the feedback on the measured deviation from the
        nominal state."""
        if memory is None or memory[1] >= self.N:
            return None, None
        plan, k, xn = memory
        u = plan[k].copy()
        if self.measures_plant:
            u = u + self.K @ (np.asarray(x_c, float) - xn)
        return u, k

    def update(self, memory, u=None, x_c_next=None):
        """Next step and nominal state."""
        plan, k, xn = memory
        s = self.system
        return (plan, k + 1, s.A @ xn + s.B @ plan[k] + self._chat)
