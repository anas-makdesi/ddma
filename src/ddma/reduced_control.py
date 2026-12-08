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
   with :math:`W = \\{0\\}` and no affine terms it equals :func:`ddma.reduction.error_range`).
3. **Shrink the specification** by that range, step by step, and **synthesise** on a grid of
   the reduced model: :func:`build_reduced_abstraction` (box images by Anas Makdesi's
   bounded-derivative cones, [makdesi2023thesis] Sec. 3.1.2, through
   :class:`ddma.jacobian_image.JacobianBoundImage`; with the exact, constant Jacobian of a
   linear model they are the exact box hulls) and :func:`ddma.safety_horizon` (backward
   recursion, R-0036 Theorem 2).
4. **Refine.** :class:`ReducedModelController` reads the plant state once, sets its memory to
   the paired reduced state and then runs the reduced model on the inputs it applies, choosing
   them from the grid controller. It never measures the plant again. R-0036, Theorem 1:
   every plant run from a certified initial state keeps the output in the safe box up to the
   horizon, for every disturbance sequence in :math:`W`.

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

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .core import (
    Box,
    Citation,
    ErrorBound,
    Guarantee,
    LinearSystem,
    SpecificationSatisfied,
)
from .core.timedomain import DiscreteTime

__all__ = [
    "ROUND",
    "ReducedModel",
    "ReducedModelController",
    "StateFeedbackHorizonController",
    "ReducedControlResult",
    "steady_state",
    "balanced_reduction",
    "error_range",
    "state_range",
    "build_reduced_abstraction",
    "output_masks",
    "control_through_reduction",
    "full_state_horizon",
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
      :class:`ddma.reduction.BalancedTruncation` behind it, if any), ``reference`` (the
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
    :func:`ddma.reduction.balanced_truncation` ([tran2017order], Sec. 3.1, square-root form,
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
    ([makdesi2023thesis] Sec. 3.1.2; :func:`ddma.jacobian_image.build_jacobian_bound_abstraction`)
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
    measures_plant: bool = field(default=False, init=False)

    @property
    def horizon(self) -> int:
        """Horizon N in steps."""
        return self.controller.horizon

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0``: the paired reduced state lies in a cell of the
        winning set at step 0 (R-0036, Corollary 3)."""
        xr = self.model.pair(np.atleast_2d(x0))
        X = self.controller.abstraction.X
        out = np.zeros(xr.shape[0], bool)
        inside = X.contains(xr)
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


def control_through_reduction(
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
    u_ref=None,
    w_ref=None,
    grid_margin: float = 0.05,
) -> ReducedControlResult:
    """Finite-horizon output safety through a reduced model (R-0036): reduce by
    :func:`balanced_reduction` (reference: the centres of ``U`` and ``W`` by default), compute
    :func:`error_range`, grid the reduced model on the box hull of its states reachable in
    ``steps`` steps from the paired ``X0`` (enlarged by ``grid_margin`` of its width per side),
    shrink the safe output box step by step, run :func:`ddma.safety_horizon` and return the
    :class:`ReducedModelController`. ``cells``: cells per reduced axis; ``inputs``: the
    input points (p, m), all in ``U``."""
    from .synthesis import safety_horizon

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
    model = balanced_reduction(plant, order, u_ref, w_ref)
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
    ctrl = ReducedModelController(model, hc, inputs, g)
    return ReducedControlResult(
        ctrl,
        abst,
        Xr,
        model,
        (elo, ehi),
        g,
        info={"order": order, "hsv": model.truncation.hsv, "cells": cells},
    )


def full_state_horizon(
    plant, X0, U, W, safe_output, steps: int, *, cells, inputs, grid_margin: float = 0.05
) -> ReducedControlResult:
    """Finite-horizon output safety on a grid of the full plant with state feedback: box images
    of :math:`A x + B u + c + E W` from the bounded-derivative cones with the exact Jacobian
    ([makdesi2023thesis] Sec. 3.1.2, :class:`ddma.jacobian_image.JacobianBoundImage`; the
    disturbance as an additive box), grid on the box hull of the states reachable in ``steps``
    steps from ``X0`` (enlarged by ``grid_margin``), :func:`ddma.safety_horizon`, and a
    :class:`StateFeedbackHorizonController` (feedback refinement, [reissig2017feedback]
    Thm. VI.3)."""
    from .jacobian_image import build_jacobian_bound_abstraction
    from .synthesis import safety_horizon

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
