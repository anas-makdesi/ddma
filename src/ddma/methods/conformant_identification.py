"""Conformant identification: the smallest uncertainty sets with which a given model explains all
recorded runs (Lützow, Kochenderfer and Althoff 2026; Lützow and Althoff 2026).

Catalogue #229 of ddma's abstraction plan (wave 11). A nominal model is given,

.. math:: x_{k+1} = f(x_k, u_k) + e_{x,k}, \\qquad y_k = g(x_k, u_k) + e_{y,k},

where :math:`u` collects control inputs, disturbances and measurement noise. In run :math:`m`
the first state is :math:`\\bar x_0^{(m)}` and the input :math:`\\bar u_k^{(m)}` up to deviations
in the zonotopes

.. math:: \\langle c_x, G_x \\mathrm{diag}(s_x) \\rangle, \\qquad
   \\langle c_u, G_u \\mathrm{diag}(s_u) \\rangle .

The templates :math:`G_x, G_u` are chosen by the user; the scales :math:`s = (s_x, s_u) \\ge 0`
(source: :math:`\\alpha`) and, for linear models, the centres :math:`c` are found by one linear
program: the smallest reachable output sets (sum of the widths of their boxes) such that the
model **conforms** to every recorded run, in one of three senses:

- ``"reachset"``: every output lies in the reachable set of its time step;
- ``"trace"``: the whole output sequence is one run of the model;
- ``"simulation"``: the recorded *states* and outputs are one run of the model.

The conditions are linear because the model is linearised along the nominal run of every record
(:class:`LinearisedRuns`). For a nonlinear model the linearisation errors are paid by the model
errors :math:`e_x, e_y`: :func:`error_bounds` encloses them, and with
:math:`E = -\\hat L` the nonlinear model conforms too ([luetzow2026datadriven], Thms. 1 and 2,
Cor. 1; theory register R-0153).

What is proven
--------------

- For the recorded runs: conformance, up to 1e-9 of the largest deviation of the same output
  (checked after the linear program is solved). Deviations below 1e-14 of the size of the terms
  behind an output (of the sums for the states and outputs up to that step) count as rounding,
  not as data; what earlier steps carry along counts up to 1e-9 of the run's largest output.
- For a new run drawn from the same law as the recorded ones: conformance with probability at
  least :math:`1 - \\zeta`, with confidence :math:`1 - \\beta` over the data
  (:meth:`ConformantModel.guarantee`; [luetzow2026datadriven], Thm. 4, by
  [campi2008exact], Thm. 1). This needs the model, the templates and the cost to be chosen
  **without** the recorded runs. A model fitted to data needs other data for the scales, and for
  a nonlinear model the cost needs its own nominal runs (``cost_runs``).
- Nothing for runs under another law, for example those of a controller designed with the model.

Code: :func:`identify` returns a :class:`ConformantModel`; :func:`fit_parameters` finds unknown
parameters of the nominal model first ([luetzow2026reachset], Alg. 3). Models:
:class:`LinearModel`, :class:`SmoothModel`, :class:`InputOutputModel` (ARX and NARX,
[luetzow2026reachset], Cor. 2).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import ceil
from typing import Any

import numpy as np

from ..core import Assumption, Citation, Guarantee, TooFewSamples, Zonotope

__all__ = [
    "RELATIONS",
    "LinearModel",
    "SmoothModel",
    "InputOutputModel",
    "Runs",
    "LinearisedRuns",
    "linearise",
    "Conditions",
    "conditions",
    "width_cost",
    "smallest_scales",
    "gauges",
    "ConformantModel",
    "ConformsToNewRuns",
    "identify",
    "ErrorBounds",
    "error_bounds",
    "witness",
    "fit_parameters",
    "identify_step",
    "StepOracle",
    "calibration_size",
    "random_rotations",
]

#: the three conformance relations, from the weakest to the strongest
RELATIONS = ("reachset", "trace", "simulation")
CONFID = "luetzow2026datadriven"
REACHSET = "luetzow2026reachset"


# ------------------------------------------------------------------------------ nominal models


def _matrix(M, name: str) -> np.ndarray:
    M = np.asarray(M, float)
    if M.ndim != 2 or not np.all(np.isfinite(M)):
        raise ValueError(f"{name} must be a finite matrix")
    return M


@dataclass(frozen=True, eq=False)
class LinearModel:
    """:math:`x^+ = A x + B u + a`, :math:`y = C x + D u + b` (``D``, ``a``, ``b`` default to 0)."""

    A: Any
    B: Any
    C: Any
    D: Any = None
    a: Any = None
    b: Any = None

    def __post_init__(self):
        A, B, C = (_matrix(getattr(self, k), k) for k in "ABC")
        n, m, p = A.shape[0], B.shape[1], C.shape[0]
        D = np.zeros((p, m)) if self.D is None else _matrix(self.D, "D")
        if A.shape != (n, n) or B.shape != (n, m) or C.shape != (p, n) or D.shape != (p, m):
            raise ValueError("A, B, C, D do not fit together")
        a = np.zeros(n) if self.a is None else np.asarray(self.a, float).reshape(n)
        b = np.zeros(p) if self.b is None else np.asarray(self.b, float).reshape(p)
        for k, v in zip(("A", "B", "C", "D", "a", "b"), (A, B, C, D, a, b)):
            object.__setattr__(self, k, v)

    linear = True

    @property
    def dims(self) -> tuple[int, int, int]:
        """``(n_x, n_u, n_y)``."""
        return self.A.shape[0], self.B.shape[1], self.C.shape[0]

    def step(self, x, u) -> np.ndarray:
        """Next states of the rows ``(x, u)``."""
        return x @ self.A.T + u @ self.B.T + self.a

    def output(self, x, u) -> np.ndarray:
        """Outputs of the rows ``(x, u)``."""
        return x @ self.C.T + u @ self.D.T + self.b

    def jacobians(self, x, u):
        """``(A, B, C, D)``, each with a first axis of length 1 (the same in every row)."""
        return self.A[None], self.B[None], self.C[None], self.D[None]


@dataclass(frozen=True, eq=False)
class SmoothModel:
    """A twice differentiable model :math:`x^+ = f(x, u)`, :math:`y = g(x, u)`.

    - ``f(x, u)``, ``g(x, u)``: on rows, from ``(k, n_x)`` and ``(k, n_u)`` to ``(k, n_x)`` and
      ``(k, n_y)``.
    - ``derivatives(x, u)``: the exact Jacobians ``(A, B, C, D)`` with a first axis of length k.
    - ``hessian_bounds(lo, hi)``: bounds ``(H_lo, H_hi)`` of shape ``(k, n_x + n_y, n_z, n_z)`` on
      the second derivatives of :math:`(f, g)` over the boxes ``[lo, hi]`` (rows) of
      :math:`z = (x, u)`; only :func:`error_bounds` needs them. The caller answers for them.
    """

    f: Callable
    g: Callable
    derivatives: Callable
    n_x: int
    n_u: int
    n_y: int
    hessian_bounds: Callable | None = None

    linear = False

    @property
    def dims(self) -> tuple[int, int, int]:
        """``(n_x, n_u, n_y)``."""
        return self.n_x, self.n_u, self.n_y

    def step(self, x, u) -> np.ndarray:
        """Next states of the rows ``(x, u)``."""
        return np.asarray(self.f(x, u), float).reshape(len(x), self.n_x)

    def output(self, x, u) -> np.ndarray:
        """Outputs of the rows ``(x, u)``."""
        return np.asarray(self.g(x, u), float).reshape(len(x), self.n_y)

    def jacobians(self, x, u):
        """``(A, B, C, D)`` at the rows ``(x, u)``."""
        return tuple(np.asarray(J, float) for J in self.derivatives(x, u))


@dataclass(frozen=True, eq=False)
class InputOutputModel:
    """:math:`y_k = h(y_{k-1}, \\dots, y_{k-p}, u_k, \\dots, u_{k-p})`, an ARX model (``linear``)
    or a NARX model of order :math:`p` ([luetzow2026reachset], eq. (14)).

    - ``h(Y, U)``: on rows, ``Y`` (k, p, n_y) with ``Y[:, i - 1]`` :math:`= y_{k-i}`, ``U``
      (k, p + 1, n_u) with ``U[:, i]`` :math:`= u_{k-i}`; returns (k, n_y).
    - ``derivatives(Y, U)``: ``(dY, dU)`` of shapes (k, p, n_y, n_y) and (k, p + 1, n_y, n_u).

    The first :math:`p` outputs of every run start the recursion as they were measured; the
    conditions begin at step :math:`p`. The inputs of the first steps are uncertain too.
    """

    h: Callable
    derivatives: Callable
    order: int
    n_u: int
    n_y: int
    linear: bool = False

    @classmethod
    def arx(cls, A, B) -> InputOutputModel:
        """:math:`y_k = \\sum_{i=1}^p A_i y_{k-i} + \\sum_{i=0}^p B_i u_{k-i}`; ``A`` (p, n_y, n_y),
        ``B`` (p + 1, n_y, n_u)."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        if A.ndim != 3 or B.ndim != 3 or len(B) != len(A) + 1:
            raise ValueError("A must have p and B must have p + 1 matrices")
        return cls(
            lambda Y, U: np.einsum("iab,kib->ka", A, Y) + np.einsum("iab,kib->ka", B, U),
            lambda Y, U: (A[None], B[None]),
            len(A), B.shape[2], A.shape[1], True,
        )  # fmt: skip

    @property
    def dims(self) -> tuple[int, int, int]:
        """``(0, n_u, n_y)``: there is no hidden first state."""
        return 0, self.n_u, self.n_y


# ---------------------------------------------------------------------------------------- data


@dataclass(frozen=True, eq=False)
class Runs:
    """Recorded runs, all of the same length :math:`N`.

    - ``u`` (M, N, n_u): the nominal inputs (disturbances and noise at their expected values);
    - ``y`` (M, N, n_y), or (M, S, N, n_y) when every nominal run was executed S times;
    - ``x0`` (M, n_x): the nominal first states (not used by an :class:`InputOutputModel`);
    - ``x`` (M, N + 1, n_x) or (M, S, N + 1, n_x): the measured states, for ``"simulation"``.

    One *run* of the probability statements is one row m, with all its executions."""

    u: Any
    y: Any
    x0: Any = None
    x: Any = None

    def __post_init__(self):
        u = np.asarray(self.u, float)
        y = np.asarray(self.y, float)
        if u.ndim != 3:
            raise ValueError("u must have shape (M, N, n_u)")
        if y.ndim == 3:
            y = y[:, None]
        M, N = u.shape[:2]
        if y.ndim != 4 or y.shape[0] != M or y.shape[2] != N:
            raise ValueError("y must have shape (M, N, n_y) or (M, S, N, n_y), as u")
        x = self.x
        if x is not None:
            x = np.asarray(x, float)
            x = x[:, None] if x.ndim == 3 else x
            if x.ndim != 4 or x.shape[:3] != (M, y.shape[1], N + 1):
                raise ValueError("x must have shape (M, N + 1, n_x) or (M, S, N + 1, n_x)")
        x0 = None if self.x0 is None else np.asarray(self.x0, float)
        if x0 is not None and (x0.ndim != 2 or len(x0) != M):
            raise ValueError("x0 must have shape (M, n_x)")
        for name, v in (("u", u), ("y", y), ("x", x), ("x0", x0)):
            if v is not None and not np.all(np.isfinite(v)):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, v)

    def __len__(self) -> int:
        return len(self.u)

    def __getitem__(self, rows) -> Runs:
        """The runs with these row numbers (an index array or a slice)."""
        return Runs(*(None if v is None else v[rows] for v in (self.u, self.y, self.x0, self.x)))


# ------------------------------------------------------------------------------- linearisation


@dataclass(frozen=True, eq=False)
class LinearisedRuns:
    """The output of every run as an affine map of the deviations.

    Output at step k of run m (a step counts from ``first``):
    :math:`\\bar y + G\\,\\mathrm{diag}(s_{\\text{factor}})\\,\\xi + Q c`,
    :math:`\\|\\xi\\|_\\infty \\le 1` ([luetzow2026reachset], Lemma 1).

    - ``reference`` (M, K, n_y): :math:`\\bar y`; ``generators`` (M or 1, K, n_y, q): :math:`G` with
      unit scales (one row when it is the same for every run); ``shifts`` (M or 1, K, n_y, n_c):
      :math:`Q`;
    - ``factor`` (q,): which scale multiplies each column;
    - ``states`` (M, N + 1, n_x): the nominal states, None for an input-output model;
    - ``level`` (M, K, n_y): size of the terms that add up to the reference (for rounding).
    """

    reference: np.ndarray
    generators: np.ndarray
    shifts: np.ndarray
    factor: np.ndarray
    n_factors: int
    first: int = 0
    states: np.ndarray | None = None
    level: np.ndarray | None = None


def _templates(model, Gx, Gu):
    n, m, _ = model.dims
    Gx = np.eye(n) if Gx is None else np.asarray(Gx, float)
    Gu = np.eye(m) if Gu is None else np.asarray(Gu, float)
    if Gx.ndim != 2 or Gu.ndim != 2 or len(Gx) != n or len(Gu) != m:
        raise ValueError(f"Gx must have {n} rows and Gu {m} rows")
    if not (np.all(np.isfinite(Gx)) and np.all(np.isfinite(Gu))):
        raise ValueError("the templates must be finite")
    return Gx, Gu


def _size(J, v) -> np.ndarray:
    """|J| |v| for every row."""
    return (np.abs(J) @ np.abs(v)[:, :, None])[:, :, 0]


def _terms(value, *products) -> np.ndarray:
    """Size of the terms that add up to ``value`` = sum of J v + a rest (an offset, or what is
    nonlinear): every product of numbers counts, so sums that cancel are seen."""
    rest = value - sum((J @ v[:, :, None])[:, :, 0] for J, v in products)
    return np.abs(value) + np.abs(rest) + sum(_size(J, v) for J, v in products)


#: steps over which the rounding of a state or output is followed, and the largest rounding that
#: may come out of it, as a share of the largest nominal value of the same output in the run.
#: Where rounding grows beyond that (unstable or chaotic models), deviations count as data.
STEPS_BACK, LARGEST_ROUNDING = 50, 1e-9


def _with_carried(own, carried, reference):
    """``level`` of a linearisation: the terms of an output itself, and what the rounding of
    earlier states or outputs carries into it."""
    largest = np.abs(reference).max(axis=1, initial=0.0, keepdims=True)
    return own + np.minimum(carried, LARGEST_ROUNDING / ROUNDING * largest)


def linearise(model, x0, u, Gx=None, Gu=None, y0=None, centre=None) -> LinearisedRuns:
    """Linearise ``model`` along the nominal runs from ``x0`` with inputs ``u``
    ([luetzow2026reachset], Cors. 1 and 2). ``Gx``, ``Gu``: templates (default:
    identity). ``y0`` (M, p, n_y): the first outputs, for an :class:`InputOutputModel`.
    ``centre`` (n_u,): added to every input."""
    Gx, Gu = _templates(model, Gx, Gu)
    u = np.asarray(u, float)
    if centre is not None:
        u = u + np.asarray(centre, float)
    if isinstance(model, InputOutputModel):
        return _linearise_io(model, np.asarray(y0, float), u, Gu)
    n, m, p = model.dims
    M, N = u.shape[:2]
    if x0 is None or np.shape(x0) != (M, n) or u.shape[2] != m:
        raise ValueError(f"x0 must have shape ({M}, {n}) and u {m} columns")
    x = np.asarray(x0, float)
    qx, qu = Gx.shape[1], Gu.shape[1]
    q = qx + N * qu
    rows = 1 if model.linear else M
    S = np.zeros((rows, n, q))  # state deviation per unit factor
    S[:, :, :qx] = Gx
    Sc = np.zeros((rows, n, n + m))
    Sc[:, :, :n] = np.eye(n)
    G, Q = np.zeros((rows, N, p, q)), np.zeros((rows, N, p, n + m))
    ref, states = np.zeros((M, N, p)), np.zeros((M, N + 1, n))
    level, carried = np.zeros((M, N, p)), np.zeros((M, N, p))
    states[:, 0] = x
    earlier = []  # effect on the state of the rounding of every earlier step, and its size
    for k in range(N):
        A, B, C, D = model.jacobians(x, u[:, k])
        col = slice(qx + k * qu, qx + (k + 1) * qu)
        ref[:, k] = model.output(x, u[:, k])
        level[:, k] = _terms(ref[:, k], (C, x), (D, u[:, k]))
        carried[:, k] = sum(_size(C @ P, e) for P, e in earlier)
        G[:, k] = C @ S
        G[:, k][:, :, col] += D @ Gu
        Q[:, k] = C @ Sc
        Q[:, k][:, :, n:] += D
        S = A @ S
        S[:, :, col] += B @ Gu
        Sc = A @ Sc
        Sc[:, :, n:] += B
        new = model.step(x, u[:, k])
        earlier = [(A @ P, e) for P, e in earlier[1 - STEPS_BACK :]]
        earlier.append((np.eye(n)[None], _terms(new, (A, x), (B, u[:, k]))))
        x = new
        states[:, k + 1] = x
    if not (np.all(np.isfinite(G)) and np.all(np.isfinite(ref))):
        raise ValueError("the nominal runs or their linearisation are not finite")
    factor = np.concatenate([np.arange(qx), qx + np.tile(np.arange(qu), N)]).astype(int)
    level = _with_carried(level, carried, ref)
    return LinearisedRuns(ref, G, Q, factor, qx + qu, 0, states, level)


def _linearise_io(model: InputOutputModel, y0, u, Gu) -> LinearisedRuns:
    o, p, m = model.order, model.n_y, model.n_u
    M, N = u.shape[:2]
    if y0.shape != (M, o, p) or N <= o or u.shape[2] != m:
        raise ValueError(f"needs the first {o} outputs of every run and more than {o} steps")
    qu = Gu.shape[1]
    rows = 1 if model.linear else M
    Y = np.concatenate([y0, np.zeros((M, N - o, p))], axis=1)
    G, Q = np.zeros((rows, N, p, N * qu)), np.zeros((rows, N, p, m))
    level, carried = np.abs(Y), np.zeros((M, N, p))
    earlier = []  # effect of the rounding of an output on the last ``order`` ones, and its size
    for k in range(o, N):
        past = Y[:, k - 1 :: -1][:, :o] if k > 0 else Y[:, :0]
        now = u[:, k::-1][:, : o + 1]
        dY, dU = (np.asarray(J, float) for J in model.derivatives(past, now))
        dY, dU = dY[:rows], dU[:rows]
        Y[:, k] = model.h(past, now)
        level[:, k] = _terms(
            Y[:, k],
            *((dY[:, i], past[:, i]) for i in range(o)),
            *((dU[:, i], now[:, i]) for i in range(o + 1)),
        )
        for effects, _ in earlier:
            effects.insert(0, sum(dY[:, i] @ P for i, P in enumerate(effects)))
            del effects[o:]
        carried[:, k] = sum(_size(effects[0], e) for effects, e in earlier if effects)
        earlier = [*earlier[1 - STEPS_BACK :], ([np.eye(p)[None]][:o], level[:, k])]
        for i in range(1, o + 1):
            G[:, k] += dY[:, i - 1] @ G[:, k - i]
            Q[:, k] += dY[:, i - 1] @ Q[:, k - i]
        for i in range(o + 1):
            G[:, k][:, :, (k - i) * qu : (k - i + 1) * qu] += dU[:, i] @ Gu
            Q[:, k] += dU[:, i]
    if not (np.all(np.isfinite(G)) and np.all(np.isfinite(Y))):
        raise ValueError("the nominal runs or their linearisation are not finite")
    factor = np.tile(np.arange(qu), N).astype(int)
    level = np.maximum.accumulate(_with_carried(level, carried, Y), axis=1)[:, o:]
    return LinearisedRuns(Y[:, o:], G[:, o:], Q[:, o:], factor, qu, o, None, level)


# --------------------------------------------------------------------------------- conditions


@dataclass(frozen=True, eq=False)
class Conditions:
    """Points that must lie in zonotopes with the unknown scales: for every row i,
    :math:`d_i = G_{b(i)} \\beta + Q_{b(i)} c`, :math:`|\\beta_j| \\le s_{\\text{factor}(j)}`
    ([luetzow2026datadriven], Prop. 1).

    - ``d`` (n, P); ``block`` (n,): b(i); ``run`` (n,): the run that row i belongs to;
    - ``G`` (n_b, P, q), ``Q`` (n_b, P, n_c), ``factor`` (q,);
    - ``rounding`` (n, P): deviations up to this size come from the arithmetic, not from the system.
    """

    d: np.ndarray
    block: np.ndarray
    run: np.ndarray
    G: np.ndarray
    Q: np.ndarray
    factor: np.ndarray
    n_factors: int
    n_runs: int
    rounding: np.ndarray | None = None

    def rest(self, c=None) -> np.ndarray:
        """:math:`d - Q c`, with what is only rounding set to 0."""
        d = self.d
        if c is not None and np.any(c):
            d = d - np.einsum("npc,c->np", self.Q[self.block], np.asarray(c, float))
        return d if self.rounding is None else np.where(np.abs(d) <= self.rounding, 0.0, d)


#: relative rounding error allowed for a computed output (about 50 units in the last place)
ROUNDING = 1e-14


def conditions(model, runs: Runs, relation: str, Gx=None, Gu=None, centre=None) -> Conditions:
    """What ``relation`` asks of the scales, for every run in ``runs``.

    ``"simulation"`` needs measured states: every recorded step is one row, linearised at the
    measured state, whose point is (next state, output); :math:`s_x = 0`
    ([luetzow2026datadriven], Def. 12)."""
    if relation not in RELATIONS:
        raise ValueError(f"relation must be one of {RELATIONS}")
    M, S, N, p = runs.y.shape
    if p != model.dims[2]:
        raise ValueError(f"the model has {model.dims[2]} outputs, the runs {p}")
    if relation == "simulation":
        return _one_step_conditions(model, runs, Gx, Gu, centre)
    if isinstance(model, InputOutputModel):
        # every execution starts from its own measured outputs
        u = np.repeat(runs.u, S, axis=0)
        y = runs.y.reshape(M * S, 1, N, p)
        lin = linearise(model, None, u, Gx, Gu, y[:, 0, : model.order], centre)
    else:
        y = runs.y
        lin = linearise(model, runs.x0, runs.u, Gx, Gu, None, centre)
    R, s = y.shape[:2]
    dev = y[:, :, lin.first :] - lin.reference[:, None]  # (R, s, K, p)
    K = dev.shape[2]
    # the size of the numbers behind every output, up to its step
    level = np.maximum(np.abs(y[:, :, lin.first :]), lin.level[:, None])
    level = ROUNDING * np.maximum.accumulate(level, axis=2)
    shared = lin.generators.shape[0] == 1
    owner = np.repeat(np.arange(M), M * S // M)  # run of each (row, execution)
    b = np.zeros(R * s, int) if shared else np.repeat(np.arange(R), s)
    q, nc = lin.generators.shape[-1], lin.shifts.shape[-1]
    if relation == "trace":
        nb = lin.generators.shape[0]
        return Conditions(
            dev.reshape(R * s, K * p), b, owner, lin.generators.reshape(nb, K * p, q),
            lin.shifts.reshape(nb, K * p, nc), lin.factor, lin.n_factors, M,
            level.reshape(R * s, K * p),
        )  # fmt: skip
    return Conditions(
        dev.reshape(R * s * K, p),
        (b[:, None] * K + np.arange(K)).ravel(),
        np.repeat(owner, K),
        lin.generators.reshape(-1, p, q),
        lin.shifts.reshape(-1, p, nc),
        lin.factor, lin.n_factors, M, level.reshape(R * s * K, p),
    )  # fmt: skip


def _one_step_conditions(model, runs: Runs, Gx, Gu, centre) -> Conditions:
    if isinstance(model, InputOutputModel) or runs.x is None:
        raise ValueError("simulation conformance needs a state-space model and measured states")
    Gx, Gu = _templates(model, Gx, Gu)
    M, S, N, p = runs.y.shape
    n, m, _ = model.dims
    if runs.x.shape[-1] != n:
        raise ValueError(f"the model has {n} states, the runs {runs.x.shape[-1]}")
    x = runs.x[:, :, :-1].reshape(-1, n)
    u = np.repeat(runs.u[:, None], S, axis=1).reshape(-1, m)
    if centre is not None:
        u = u + np.asarray(centre, float)
    z = np.hstack([runs.x[:, :, 1:].reshape(-1, n), runs.y.reshape(-1, p)])
    A, B, C, D = model.jacobians(x, u)
    BD = np.concatenate([B, D], axis=1)
    d = z - np.hstack([model.step(x, u), model.output(x, u)])
    size = np.maximum(np.abs(z), _terms(z - d, (np.concatenate([A, C], axis=1), x), (BD, u)))
    qx, qu = Gx.shape[1], Gu.shape[1]
    return Conditions(
        d,
        np.zeros(len(d), int) if len(BD) == 1 else np.arange(len(d)),
        np.repeat(np.arange(M), S * N),
        BD @ Gu,
        np.concatenate([np.zeros((len(BD), n + p, n)), BD], axis=2),
        qx + np.arange(qu),
        qx + qu,
        M,
        ROUNDING * size,
    )


# ------------------------------------------------------------------------------- linear program


def _by_factor(A, factor, n_factors) -> np.ndarray:
    """Sums of the columns (last axis) of ``A`` that share a scale."""
    out = np.zeros((*A.shape[:-1], n_factors))
    for j in np.unique(factor):
        out[..., j] = A[..., factor == j].sum(axis=-1)
    return out


def _directions(G) -> np.ndarray:
    """For planar zonotopes with generators ``G`` (n_b, 2, q): the directions that decide
    membership whatever the scales are: the normals of all generators, and the axes (needed when
    all generators are parallel or zero). For one dimension: the axis."""
    nb, P, _ = G.shape
    axes = np.broadcast_to(np.eye(P), (nb, P, P))
    if P == 1:
        return axes
    normals = np.stack([-G[:, 1], G[:, 0]], axis=2)
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
    return np.concatenate([axes, normals], axis=1)


def _facets(con: Conditions):
    """``(H, W, h)``: containment of every point is ``H s + W c >= h`` (P <= 2)."""
    D = _directions(con.G)  # (nb, nd, P)
    H = _by_factor(np.abs(D @ con.G), con.factor, con.n_factors)
    W = D @ con.Q
    nb, nd = D.shape[:2]
    up, down = np.full((nb, nd), -np.inf), np.full((nb, nd), -np.inf)
    val = np.einsum("nip,np->ni", D[con.block], con.d)
    np.maximum.at(up, con.block, val)
    np.maximum.at(down, con.block, -val)
    H = np.concatenate([H, H]).reshape(-1, con.n_factors)
    W = np.concatenate([W, -W]).reshape(len(H), W.shape[-1])
    h = np.concatenate([up, down]).ravel()
    used = np.isfinite(h)
    return H[used], W[used], h[used]


#: the smallest tolerances HiGHS accepts: ties between the scales are broken by small costs
TOLERANCES = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


class _Infeasible(ValueError):
    """No scales make the model conform."""


def _linprog(c, **kw):
    from scipy.optimize import linprog

    res = linprog(c, method="highs", options=TOLERANCES, **kw)
    if res.status not in (0, 2):
        res = linprog(c, method="highs", options={**TOLERANCES, "presolve": False}, **kw)
    if res.status == 2:
        raise _Infeasible(
            "no scales make the model conform: some recorded deviation cannot be produced by any "
            "uncertainty of the templates; add generators ([luetzow2026datadriven], Remark 2), or "
            "scale the outputs if one is more than about 1e6 times smaller than its uncertainty"
        )
    if res.x is None or res.status != 0:
        raise RuntimeError(f"the linear program was not solved: {res.message}")
    return res.x


def _solve_facets(cost, shift_cost, start, H, W, h, n_add: int = 200):
    """min cost s + shift_cost |c + start| s.t. H s + W c >= h, rows added when violated."""
    nf, nc = len(cost), len(shift_cost)
    full = np.hstack([H, W, np.zeros((len(h), nc))])
    c = np.concatenate([cost, np.zeros(nc), shift_cost])
    # t >= |c + start|
    eye = np.eye(nc)
    size_rows = np.block([[np.zeros((nc, nf)), eye, -eye], [np.zeros((nc, nf)), -eye, -eye]])
    size_rhs = np.concatenate([-start, start])
    bounds = [(0, None)] * nf + [(None, None)] * nc + [(0, None)] * nc
    keep = np.zeros(len(h), bool)
    size = H.sum(axis=1)
    # rows that no scale can help must hold by themselves
    score = np.where(size > 0, h / np.where(size > 0, size, 1.0), np.inf)
    keep[np.argsort(-score, kind="stable")[:n_add]] = True
    while True:
        v = _linprog(
            c, A_ub=np.vstack([-full[keep], size_rows]), b_ub=np.r_[-h[keep], size_rhs],
            bounds=bounds,
        )  # fmt: skip
        gap = h - full @ v
        gap[keep] = -np.inf
        bad = np.flatnonzero(gap > 1e-10)
        if not len(bad):
            return v[:nf], v[nf : nf + nc]
        keep[bad[np.argsort(-gap[bad], kind="stable")[:n_add]]] = True


def _factor_program(con: Conditions):
    """Sparse equality rows ``G beta`` and the pairs (row of ``con``, scale) of every beta. Only the
    columns of ``G`` that are not zero get a variable."""
    from scipy import sparse

    n, P = con.d.shape
    active = np.abs(con.G).max(axis=1) > 0  # (nb, q)
    row, col = np.nonzero(active[con.block])
    values = con.G[con.block[row], :, col]  # (n_beta, P)
    r = (row[:, None] * P + np.arange(P)).ravel()
    A = sparse.csr_matrix(
        (values.ravel(), (r, np.repeat(np.arange(len(row)), P))), shape=(n * P, len(row))
    )
    A.eliminate_zeros()
    return A, row, con.factor[col]


def _solve_factors(cost, shift_cost, start, con: Conditions, slack=None):
    """The same program with one variable per factor (any dimension;
    [luetzow2026reachset], Lemma 4). ``slack`` (n, P): how far a point may miss."""
    from scipy import sparse

    n, P = con.d.shape
    A, _, scale = _factor_program(con)
    nb, nf, nc = A.shape[1], len(cost), len(shift_cost)
    # variables: s, c, |c + start|, beta+, beta-
    Qn = sparse.csr_matrix(con.Q[con.block].reshape(n * P, nc))
    zero = sparse.csr_matrix((n * P, nf)), sparse.csr_matrix((n * P, nc))
    slack = np.zeros(0) if slack is None else slack.ravel()
    ns = len(slack)
    rest = sparse.identity(n * P, format="csr")[:, :ns]
    A_eq = sparse.hstack([zero[0], Qn, zero[1], A, -A, rest], format="csr")
    pick = sparse.csr_matrix((-np.ones(nb), (np.arange(nb), scale)), shape=(nb, nf))
    eye, one = sparse.identity(nb, format="csr"), sparse.identity(nc, format="csr")
    none = sparse.csr_matrix((nc, nf)), sparse.csr_matrix((nc, 2 * nb + ns))
    A_ub = sparse.vstack(
        [
            sparse.hstack(
                [pick, sparse.csr_matrix((nb, 2 * nc)), eye, eye, sparse.csr_matrix((nb, ns))]
            ),
            sparse.hstack([none[0], one, -one, none[1]]),
            sparse.hstack([none[0], -one, -one, none[1]]),
        ],
        format="csr",
    )
    v = _linprog(
        np.concatenate([cost, np.zeros(nc), shift_cost, np.zeros(2 * nb + ns)]),
        A_ub=A_ub, b_ub=np.concatenate([np.zeros(nb), -start, start]),
        A_eq=A_eq, b_eq=con.d.ravel(),
        bounds=[(0, None)] * nf + [(None, None)] * nc + [(0, None)] * (nc + 2 * nb)
        + [(-r, r) for r in slack],
    )  # fmt: skip
    s = v[:nf].copy()
    used = np.abs(v[nf + 2 * nc : nf + 2 * nc + nb] - v[nf + 2 * nc + nb : nf + 2 * nc + 2 * nb])
    np.maximum.at(s, scale, used)
    return s, v[nf : nf + nc]


#: a point counts as contained when it misses by at most this share of the largest deviation of
#: the same output (the tolerance of the linear programs is 1e-10)
SLACK = 1e-9


def _units(d) -> np.ndarray:
    """The largest deviation of every output (1 where all are 0)."""
    unit = np.abs(d).max(axis=0, initial=0.0)
    return np.where(unit > 0, unit, 1.0)


def _block_units(con: Conditions, d, floor: float = 1e-15) -> np.ndarray:
    """A size for every output of every block (n_b, P): the largest deviation there, but at least
    the largest one anywhere, reduced as the sets with unit scales are, and at least ``floor``
    times the largest recorded one (before a centre is taken off)."""
    nb, P = con.G.shape[:2]
    here = np.zeros((nb, P))
    np.maximum.at(here, con.block, np.abs(d))
    width = np.abs(con.G).sum(axis=2)
    unit = np.maximum(here, _units(d) * width / _units(width))
    unit = np.maximum(unit, floor * np.abs(con.d).max(axis=0, initial=0.0))
    return np.where(unit > 0, unit, _units(d))


def smallest_scales(con: Conditions, cost, shifts=None, tie: float = 1e-4):
    """``(s, c)``: the scales (and centres) of smallest ``cost @ s`` that satisfy ``con``
    ([luetzow2026datadriven], eq. (23); [luetzow2026reachset], eq. (22)).

    ``shifts``: mask of the centre coordinates that may move (default: none). ``tie``: every cost
    is raised by a small fixed random share of this size; a cost of 0 and the distance of a
    centre from 0 get this share of the smallest positive cost (for a centre: per effect on the
    outputs). Then the solution is unique for
    almost every addition, as the probability statement needs (R-0153). With one or two outputs
    per row the conditions are written by facets, otherwise with one variable per factor.

    Outputs are measured in units of their largest deviation, step by step, and scales in units
    of their largest effect, so outputs of very different sizes are kept apart. If the generators
    of a run differ by more than about 1e9, the points are allowed to miss by 1e-9 of these units.
    The result is checked. The solver may lose the small additions to the costs, for example when
    one scale has less than 1e-4 of the cost of another; :func:`identify` tests whether that
    happened (``ConformantModel.unique``). Outputs in comparable units avoid it."""
    return _smallest_scales(con, cost, shifts, tie)[:2]


#: change of the costs (relative to the largest one) that must not change a unique solution; a
#: hundred times the tolerance of the solver
RESOLVED = 1e-8


def _smallest_scales(con: Conditions, cost, shifts=None, tie: float = 1e-4, test: bool = False):
    """:func:`smallest_scales`, with ``test`` whether the solution is the only one (it stays the
    solution when the costs move a little in random directions and in the opposite ones; R-0153,
    item 5), and the units in which the points were compared."""
    cost = np.asarray(cost, float).reshape(con.n_factors)
    if np.any(cost < 0) or not np.all(np.isfinite(cost)):
        raise ValueError("the cost must be finite and nonnegative")
    if not tie > 0:
        raise ValueError("tie must be positive: the solution has to be unique")
    nc, nf = con.Q.shape[2], con.n_factors
    shifts = np.zeros(nc, bool) if shifts is None else np.asarray(shifts, bool).reshape(nc)
    low = cost[cost > 0].min(initial=np.inf)
    low = low if np.isfinite(low) else 1.0
    # random shares between 1/2 and 1, no two of them close together
    rng, count = np.random.default_rng(0), nf + nc
    share = 0.5 + 0.5 * (rng.permutation(count) + 0.5 * rng.uniform(size=count)) / count
    noise = share * tie
    a = np.where(cost > 0, cost * (1 + noise[:nf]), low * noise[:nf])
    # a centre pays for its effect as the cheapest scale does
    effect = _by_factor(np.abs(con.G).sum(axis=(0, 1)), con.factor, nf)
    priced = (cost > 0) & (effect > 0)
    price = np.min(cost[priced] / effect[priced], initial=np.inf)
    moved = np.abs(con.Q).sum(axis=(0, 1))
    b = np.where((moved > 0) & np.isfinite(price), moved * np.nan_to_num(price), low)
    b = (b * noise[nf:])[shifts]
    # start from centres that explain most of a common offset, and look for the rest
    Q, c0, d = con.Q[:, :, shifts], np.zeros(shifts.sum()), con.rest()
    if not d.any():
        return np.zeros(nf), np.zeros(nc), True, _block_units(con, d)
    if shifts.any():
        for _ in range(3):
            rows = (Q / _units(d)[:, None])[con.block].reshape(-1, len(c0))
            size = _units(rows)
            step = np.linalg.lstsq(rows / size, (d / _units(d)).ravel(), rcond=1e-10)[0]
            c0 = c0 + step / size
            start = np.zeros(nc)
            start[shifts] = c0
            d = con.rest(start)
    # Measure in units of what the centres leave. Points that they explain exactly leave only
    # rounding, a bad unit; so with centres also in larger ones.
    units, found = [], []
    for floor in (1e-15, 1e-6, 1e-3, 1.0) if shifts.any() else (1e-15,):
        unit = _block_units(con, d, floor)
        if units and np.array_equal(unit, units[-1]):
            continue
        units.append(unit)
        try:
            s, c, only = _scales_in_units(con, a, b, Q, c0, d, shifts, unit)
            found.append((float(a @ s + b @ np.abs(c[shifts])), s, c, only))
        except (_Infeasible, RuntimeError) as error:
            failed = error
    # the cheapest answer that is right in the smallest units possible
    for unit in units:
        right = [f for f in found if np.all(gauges(con, f[1], f[2], unit) <= 1 + 1e-7)]
        if right:
            price, s, c, only = min(right, key=lambda f: f[0])
            # a cheaper answer in larger units: too imprecise to use, but this one is in doubt
            certain = price <= min(f[0] for f in found) * (1 + 1e-3)
            return s, c, test and certain and only(unit), unit
    raise failed


def _scales_in_units(con: Conditions, a, b, Q, c0, d, shifts, unit):
    """The program of :func:`_smallest_scales` with the outputs of every block in ``unit``: the
    scales, the centres and a test whether they are the only solution."""
    nf = con.n_factors

    def effects(unit):
        """Largest effect of every scale and every centre on an output."""
        gs = np.zeros(nf)
        largest = np.abs(con.G / unit[:, :, None]).max(axis=(0, 1), initial=0.0)
        np.maximum.at(gs, con.factor, largest)
        return gs, np.abs(Q / unit[:, :, None]).max(axis=(0, 1), initial=0.0)

    gs, qs = effects(unit)
    acts = gs > 0
    gs = np.where(acts, gs, 1.0)
    moves = qs > 0
    qs = np.where(moves, qs, 1.0)
    scaled = replace(
        con,
        d=d / unit[con.block],
        G=con.G / unit[:, :, None] / gs[con.factor],
        Q=Q / unit[:, :, None] / qs,
    )
    a, b = a / gs, b / qs
    top = max(a[acts].max(initial=0.0), b[moves].max(initial=0.0)) or 1.0
    # a scale or centre without effect stays at 0, whatever it costs
    a, b = np.where(acts, a / top, 1.0), np.where(moves, b / top, 1.0)
    # far from 0 only the sign of a centre matters for its cost (the solver needs moderate numbers)
    start = np.clip(c0 * qs, -1e6, 1e6)
    facets = _facets(scaled) if con.d.shape[1] <= 2 else None

    def solve(a, b):
        if facets is not None:
            return np.concatenate(_solve_facets(a, b, start, *facets))
        try:
            return np.concatenate(_solve_factors(a, b, start, scaled))
        except _Infeasible:
            # entries below 1e-9 count as 0 in the solver, and outputs that have shrunk to rounding
            # need not be matched better than that
            slack = np.full(scaled.d.shape, SLACK / 2)
            if con.rounding is not None:
                slack = np.maximum(slack, np.minimum(2 * con.rounding / unit[con.block], 1e3))
            return np.concatenate(_solve_factors(a, b, start, scaled, slack))

    v = solve(a, b)
    s, c = np.maximum(v[:nf], 0.0) / gs, c0 + v[nf:] / qs
    full = np.zeros(len(shifts))
    full[shifts] = c
    if not np.all(gauges(con, s, full, unit) <= 1 + 1e-7):
        raise RuntimeError(
            "the linear program was not solved accurately enough: the sets miss some recorded "
            "deviations (outputs or templates of extremely different sizes?)"
        )

    def only(finest):
        # a move counts by its effect in the units in which the answer was checked
        effect = np.concatenate(effects(finest)) / np.concatenate([gs, qs])
        return _only_solution(solve, a, b, v, 1e-6 / np.maximum(effect, 1.0))

    return s, full, only


def _only_solution(solve, a, b, v, still) -> bool:
    """Does ``v`` stay the solution when the costs move by :data:`RESOLVED` along random
    directions and against them (``still``: moves that do not count)? Another solution of the
    same cost is better in one of the two, unless a direction happens to treat both alike; hence
    three directions."""
    if min(a.min(initial=1.0), b.min(initial=1.0)) < 2 * RESOLVED:
        return False  # the solver can hardly tell such a cost from 0
    rng = np.random.default_rng(1)
    try:
        for _ in range(3):
            move = RESOLVED * rng.uniform(-1, 1, len(v))
            for t in (move, -move):
                other = solve(a + t[: len(a)], b + t[len(a) :])
                if np.any(np.abs(other - v) > still):
                    return False
    except (_Infeasible, RuntimeError):
        return False
    return True


def gauges(con: Conditions, s, c=None, unit=None) -> np.ndarray:
    """For every row of ``con`` the smallest t for which the point lies in the zonotope with the
    scales ``t s`` (centre fixed); the row conforms if t <= 1. ``inf``: no t works.

    A distance is ignored if it is only rounding, and below 1e-9 of the size of that output there:
    the larger of the deviation of the point itself and the half width of the set (or ``unit``,
    (n_b, P)). So the answer for one row does not depend on the other rows."""
    s = np.asarray(s, float)
    d = con.rest(c)
    G = con.G * s[con.factor]
    size = np.maximum(np.abs(d), np.abs(G).sum(axis=2)[con.block])
    size = np.maximum(size, 1e-6 * np.abs(con.d))  # rounding when a centre was taken off
    rounding = np.zeros_like(size) if con.rounding is None else 2 * con.rounding
    if unit is not None:
        size = np.maximum(size, unit[con.block])
    size = np.where(size > 0, size, 1.0)
    if con.d.shape[1] > 2:
        slack = np.maximum(SLACK, rounding / size)
        # 200 rows in one program (they are independent), one by one where that has no answer
        out = np.full(len(d), np.nan)
        for i in range(0, len(d), 200):
            rows = np.arange(i, min(i + 200, len(d)))
            r = size[rows]
            Gi, di = G[con.block[rows]] / r[:, :, None], d[rows] / r
            t = _gauges_together(Gi, di, slack[rows])
            if t is None:
                t = np.array([_gauge_lp(g, v, z) for g, v, z in zip(Gi, di, slack[rows])])
            out[rows] = t
        return out
    size = np.maximum(size, rounding / SLACK)
    out = np.zeros(len(d))
    for i in range(0, len(d), 4096):
        rows = slice(i, i + 4096)
        r = size[rows]
        Gi = G[con.block[rows]] / r[:, :, None]
        D = _directions(Gi)
        have = np.abs(D @ Gi).sum(axis=2)
        need = np.abs(np.einsum("nip,np->ni", D, d[rows] / r)) - SLACK
        t = np.where(have > 0, need / np.where(have > 0, have, 1.0), 0.0)
        t = np.where((have <= 1e-14) & (need > 0), np.inf, t)
        out[rows] = np.maximum(t, 0.0).max(axis=1)
    return out


def _gauges_together(G, d, slack):
    """:func:`_gauge_lp` for several rows in one sparse program; None if it was not solved, for
    example because one row has no answer."""
    from scipy import sparse
    from scipy.optimize import linprog

    n, P = d.shape
    con = Conditions(d, np.arange(n), np.arange(n), G, G[:, :, :0], np.arange(G.shape[2]), 0, n)
    A, row, _ = _factor_program(con)
    nb, m = A.shape[1], n * P
    # variables: t per row, beta+, beta-, slack
    A_eq = sparse.hstack([sparse.csr_matrix((m, n)), A, -A, sparse.identity(m)], format="csr")
    pick = sparse.csr_matrix((-np.ones(nb), (np.arange(nb), row)), shape=(nb, n))
    one = sparse.identity(nb)
    A_ub = sparse.hstack([pick, one, one, sparse.csr_matrix((nb, m))], format="csr")
    res = linprog(
        np.concatenate([np.ones(n), np.zeros(2 * nb + m)]),
        A_ub=A_ub, b_ub=np.zeros(nb), A_eq=A_eq, b_eq=d.ravel(),
        bounds=[(0, None)] * (n + 2 * nb) + [(-z, z) for z in slack.ravel()],
        method="highs", options=TOLERANCES,
    )  # fmt: skip
    return res.x[:n] if res.status == 0 else None


def _gauge_lp(G, d, slack=SLACK, factors: bool = False):
    """min t with d = G beta + z, |beta| <= t, |z| <= slack (inf if there is none); with
    ``factors`` the pair (t, beta)."""
    from scipy.optimize import linprog

    beta = np.zeros(G.shape[1])
    use = np.abs(G).max(axis=0, initial=0.0) > 0
    G = G[:, use]
    slack = np.broadcast_to(slack, d.shape)
    if np.all(np.abs(d) <= slack):
        return (0.0, beta) if factors else 0.0
    P, q = G.shape
    if q == 0:
        return (np.inf, beta) if factors else np.inf
    one = np.ones((q, 1))
    A_ub = np.block([[np.eye(q), np.zeros((q, P)), -one], [-np.eye(q), np.zeros((q, P)), -one]])
    problem = dict(
        c=np.r_[np.zeros(q + P), 1.0], A_ub=A_ub, b_ub=np.zeros(2 * q),
        A_eq=np.hstack([G, np.eye(P), np.zeros((P, 1))]), b_eq=d,
        bounds=[(None, None)] * q + [(-z, z) for z in slack] + [(0, None)],
    )  # fmt: skip
    for options in (TOLERANCES, {**TOLERANCES, "presolve": False}, {}):
        res = linprog(method="highs", options=options, **problem)
        if res.status == 0:
            beta[use] = res.x[:q]
            return (float(res.x[-1]), beta) if factors else float(res.x[-1])
        if res.status == 2:
            return (np.inf, beta) if factors else np.inf
    raise RuntimeError(f"the linear program was not solved: {res.message}")


# --------------------------------------------------------------------------------------- cost


def random_rotations(n: int, count: int, rng) -> np.ndarray:
    """``count`` random orthogonal matrices (count, n, n) for :func:`width_cost`."""
    Q, R = np.linalg.qr(rng.standard_normal((count, n, n)))
    return Q * np.sign(np.einsum("kii->ki", R))[:, None, :]


def width_cost(lin: LinearisedRuns, weights=None, rotations=None) -> np.ndarray:
    """The cost of every scale: half the edge lengths of the box around every reachable output
    set, added over outputs, steps (with ``weights``) and runs ([luetzow2026reachset], Lemma 2).
    ``rotations`` (n_v, n_y, n_y): add the boxes in these rotated axes instead
    ([luetzow2026datadriven], Def. 8, Lemma 2)."""
    G = lin.generators
    w = np.ones(G.shape[1]) if weights is None else np.asarray(weights, float)
    if w.shape != (G.shape[1],) or np.any(w < 0):
        raise ValueError(f"weights must be {G.shape[1]} nonnegative numbers")
    V = np.eye(G.shape[2])[None] if rotations is None else np.asarray(rotations, float)
    total = sum(np.einsum("k,mkpq->q", w, np.abs(R @ G)) for R in V)
    copies = len(lin.reference) if len(G) == 1 else 1
    return _by_factor(total * copies, lin.factor, lin.n_factors)


# ------------------------------------------------------------------------------------- result


@dataclass(frozen=True, eq=False)
class ConformsToNewRuns:
    """The model with its uncertainty sets conforms, in the sense of ``relation``, to a new run
    drawn from the law of the recorded runs with probability at least ``probability``; nothing is
    said about runs under another law, such as those of a controller designed with the model."""

    relation: str
    probability: float
    kind: str = field(default="conforms_to_new_runs", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "claim",
            "kind": self.kind,
            "relation": self.relation,
            "probability": float(self.probability),
        }


@dataclass(frozen=True, eq=False)
class ConformantModel:
    """A nominal model with identified uncertainty sets (:func:`identify`).

    - ``scales_x``, ``scales_u``: :math:`s_x, s_u`; ``centre_x``, ``centre_u``: :math:`c_x, c_u`;
      ``Gx``, ``Gu``: the templates;
    - ``cost``: value of the cost; ``n_runs``: recorded runs; ``n_decision``: how many numbers the
      program could choose (scales that the relation uses, and free centre coordinates);
    - ``free_of_data``: whether the cost was fixed without the recorded runs;
    - ``joint``: whether the nominal model came out of the same linear program
      (:func:`identify_step`);
    - ``units``: for linear models, the size of the recorded deviations per condition, below 1e-9
      of which :meth:`conforms` ignores a distance (None: the size of the set there);
    - ``unique``: whether ddma made sure that the solution is
      unique (it stays the solution when the costs change by ``RESOLVED``).
    """

    model: Any
    relation: str
    Gx: np.ndarray
    Gu: np.ndarray
    scales_x: np.ndarray
    scales_u: np.ndarray
    centre_x: np.ndarray
    centre_u: np.ndarray
    cost: float
    n_runs: int
    n_decision: int
    free_of_data: bool
    joint: bool = False
    units: np.ndarray | None = None
    unique: bool = True

    @property
    def scales(self) -> np.ndarray:
        """:math:`(s_x, s_u)`."""
        return np.concatenate([self.scales_x, self.scales_u])

    @property
    def centre(self) -> np.ndarray:
        """:math:`(c_x, c_u)`."""
        return np.concatenate([self.centre_x, self.centre_u])

    def initial_set(self) -> Zonotope:
        """The set of deviations of the first state."""
        return Zonotope(self.centre_x, self.Gx * self.scales_x)

    def input_set(self) -> Zonotope:
        """The set of deviations of the input at every step."""
        return Zonotope(self.centre_u, self.Gu * self.scales_u)

    def conforms(self, runs: Runs, relation: str | None = None, tol: float = 1e-7) -> np.ndarray:
        """For every run whether the **linearised** model conforms to it (for a linear model:
        the model). For a nonlinear model, yes implies that the model with the errors of
        :func:`error_bounds` conforms; no may be wrong.

        ``relation``: another relation than the identified one. A model identified for
        ``"simulation"`` has no uncertain first state."""
        relation = relation or self.relation
        con = conditions(self.model, runs, relation, self.Gx, self.Gu)
        units = self.units if relation == self.relation else None
        if units is not None and units.shape != con.G.shape[:2]:
            units = None  # runs of another length
        bad = gauges(con, self.scales, self.centre, units) > 1 + tol
        out = np.ones(con.n_runs, bool)
        out[con.run[bad]] = False
        return out

    def output_sets(self, x0, u, y0=None) -> list[list[Zonotope]]:
        """The reachable output sets of the linearised model, per run and step (exact for a
        linear model; [luetzow2026reachset], Thm. 1 without the error term)."""
        lin = linearise(self.model, x0, u, self.Gx, self.Gu, y0)
        G = lin.generators * self.scales[lin.factor]
        mid = lin.reference + lin.shifts @ self.centre
        return [
            [Zonotope(mid[m, k], G[m if len(G) > 1 else 0, k]) for k in range(mid.shape[1])]
            for m in range(len(mid))
        ]

    def expected_coverage(self) -> float:
        """Lower bound :math:`1 - d / (M + 1)` on the average, over the recorded runs, of the
        probability that a new run conforms ([luetzow2026datadriven], eq. (25a))."""
        self._check_free()
        return max(0.0, 1.0 - self.n_decision / (self.n_runs + 1))

    def violation(self, beta: float) -> float:
        """:math:`\\zeta`: with confidence :math:`1 - \\beta` a new run conforms with probability
        at least :math:`1 - \\zeta` ([luetzow2026datadriven], eq. (25b); [campi2008exact],
        Thm. 1)."""
        from .bound_estimators import scenario_violation

        self._check_free()
        if self.n_decision == 0:
            raise ValueError("no scale was identified")
        return scenario_violation(self.n_runs, self.n_decision, beta)

    def _check_free(self) -> None:
        if not self.free_of_data:
            raise ValueError(
                "the cost was computed from the recorded runs, so there is no bound for new ones: "
                "pass cost_runs, nominal runs drawn separately, to identify"
            )

    def guarantee(self, beta: float = 0.01) -> Guarantee:
        """The probability statement for a new run (R-0153). It rests on assumptions that ddma
        cannot check: independent runs, and a model chosen without them."""
        zeta = self.violation(beta)
        return Guarantee(
            ConformsToNewRuns(self.relation, 1.0 - zeta),
            assumptions=(
                Assumption(
                    "iid_runs",
                    "the recorded runs and the new one are independent draws from one law of "
                    "(first state, inputs, measurements)",
                    parameters={"M": self.n_runs, "d": self.n_decision, "zeta": zeta},
                    source=Citation(CONFID, "Assumption 1"),
                ),
                *(
                    ()
                    if self.joint
                    else (
                        Assumption(
                            "chosen_without_the_runs",
                            "the nominal model, the templates and the cost do not depend on the "
                            "recorded runs",
                            source=Citation(CONFID, "Sec. III-D, Assumption 1"),
                        ),
                    )
                ),
                *(
                    ()
                    if self.unique and not self.joint
                    else (
                        Assumption(
                            "unique_solution",
                            "the linear program has one solution (for one step of an unknown "
                            "model: true for almost all data if first states, inputs and "
                            "disturbances have densities)",
                            source=Citation("campi2008exact", "Assumption 1"),
                        ),
                    )
                ),
                *(
                    ()
                    if self.model.linear
                    else (
                        Assumption(
                            "linearisation_errors_paid",
                            "the model errors e_x, e_y range over sets that contain the negated "
                            "linearisation errors (error_bounds); without them the statement is "
                            "about the linearised model",
                            source=Citation(CONFID, "eq. (11), Thm. 1"),
                        ),
                    )
                ),
            ),
            confidence=1.0 - beta,
            sources=(Citation(CONFID, "Thm. 4"), Citation("campi2008exact", "Thm. 1")),
            results=("R-0153",),
        )

    def scaled(self, factor: float) -> ConformantModel:
        """The same model with all scales multiplied by ``factor`` >= 0, for example the
        largest gauge of runs kept aside (split conformal calibration, the ablation of
        [luetzow2026datadriven], Sec. VI-B). The probability statements are not carried over."""
        if not factor >= 0:
            raise ValueError("factor must be nonnegative")
        return replace(
            self,
            scales_x=self.scales_x * factor,
            scales_u=self.scales_u * factor,
            cost=self.cost * factor,
            free_of_data=False,
        )


def identify(
    model, runs: Runs, relation: str = "reachset", Gx=None, Gu=None, *, cost_runs=None,
    centre: bool = False, weights=None, rotations=None, tie: float = 1e-4,
) -> ConformantModel:  # fmt: skip
    """The least conservative uncertainty sets with which ``model`` conforms to ``runs``.

    Parameters
    ----------
    model : :class:`LinearModel`, :class:`SmoothModel` or :class:`InputOutputModel`.
    runs : the recorded :class:`Runs`.
    relation : ``"reachset"``, ``"trace"`` or ``"simulation"`` (needs measured states; the first
        state is then exact, :math:`s_x = 0`).
    Gx, Gu : templates of the deviations (columns; default: identity, i.e. boxes).
    cost_runs : ``(x0, u)`` of nominal runs that the cost adds up (for an input-output model
        ``(y0, u)``), drawn without looking at ``runs``. Default: the nominal runs of ``runs``;
        then only a linear model has a statement about new runs, because its cost is the same
        for all runs up to a factor.
    centre : let the centres :math:`c` move too (linear models only).
    weights, rotations : see :func:`width_cost`. tie : see :func:`smallest_scales`.
    """
    if centre and not model.linear:
        raise ValueError(
            "the centres enter a nonlinear model nonlinearly: make them parameters of the model "
            "and use fit_parameters"
        )
    Gx, Gu = _templates(model, Gx, Gu)
    con = conditions(model, runs, relation, Gx, Gu)
    io = isinstance(model, InputOutputModel)
    if cost_runs is not None:
        first, u = cost_runs
    elif io:
        first, u = runs.y[:, 0, : model.order], runs.u
    else:
        u = runs.u
        first = runs.x0 if runs.x0 is not None else None if runs.x is None else runs.x[:, 0, 0]
    lin = linearise(model, None if io else first, u, Gx, Gu, first if io else None)
    cost = width_cost(lin, weights, rotations)
    n, m, _ = model.dims
    qx = Gx.shape[1]
    used = np.zeros(con.n_factors, bool)
    used[np.unique(con.factor)] = True
    free = np.zeros(n + m, bool)
    if centre:
        free[n if relation == "simulation" else 0 :] = True
    s, c, unique, units = _smallest_scales(con, np.where(used, cost, 0.0), free, tie, test=True)
    s = np.where(used, s, 0.0)
    return ConformantModel(
        model, relation, Gx, Gu, s[:qx], s[qx:], c[:n], c[n:], float(cost @ s), len(runs),
        int(used.sum() + free.sum()), bool(cost_runs is not None or model.linear),
        units=units if model.linear else None, unique=unique,
    )  # fmt: skip


def calibration_size(n_runs: int, n_decision: int) -> int:
    """How many runs split conformal calibration must keep aside so that one factor has at least
    the expected coverage of :func:`identify` with all ``n_runs`` runs
    ([luetzow2026datadriven], Sec. VI-B): :math:`\\lceil (M + 1) / d \\rceil - 1`."""
    return ceil((int(n_runs) + 1) / int(n_decision)) - 1


# ------------------------------------------------------------------ one step as a set-valued map


@dataclass(frozen=True, eq=False)
class StepOracle:
    """The linear model :math:`x^+ \\in A x + B u + a \\oplus W` as a successor oracle
    (:mod:`ddma.core.bound.oracles`), with the disturbance set :math:`W` of ``identified``, a
    :class:`ConformantModel` from :func:`identify_step`; ``beta``: the confidence parameter
    :math:`\\beta`."""

    A: np.ndarray
    B: np.ndarray
    a: np.ndarray
    identified: ConformantModel
    beta: float = 0.01

    name = "conformant_step"
    sources = (Citation(CONFID, "eq. (23), Thm. 4"),)

    @property
    def W(self) -> Zonotope:
        """The identified disturbance set."""
        return self.identified.input_set()

    def box_image(self, lo, hi, u):
        """Interval hulls ``(ylo, yhi)`` of the successors of the cells ``[lo, hi]`` (rows)
        under the inputs ``u`` (rows)."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        u = np.asarray(u, float).reshape(len(lo), -1)
        W = self.W
        mid = (lo + hi) / 2 @ self.A.T + u @ self.B.T + self.a + W.center
        rad = (hi - lo) / 2 @ np.abs(self.A).T + np.abs(W.generators).sum(axis=1)
        return mid - rad, mid + rad

    def assumption(self) -> Assumption:
        """That the model holds everywhere. The data support it only for all states and inputs
        up to a probability, so it is not certified."""
        zeta = self.identified.violation(self.beta)
        return Assumption(
            "conformant_step",
            "x+ - (A x + B u + a) lies in W for every state, input and disturbance; W was "
            "identified together with A, B, a from independent transitions; if that solution is "
            "unique, a new transition from the same law fails with probability at most zeta",
            origin="estimated",
            parameters={"A": self.A, "B": self.B, "a": self.a, "W": self.W.generators},
            certified=False,
            confidence=1.0 - self.beta,
            violation=zeta,
            source=Citation(CONFID, "Thm. 4"),
            results=("R-0153",),
        )


def identify_step(X, U, Xn, beta: float = 0.01) -> StepOracle:
    """The linear model :math:`x^+ \\in A x + B u + a \\oplus W` with the smallest box
    :math:`W` (sum of the edges) that conforms to the independent transitions
    ``(X, U, Xn)`` (rows).

    For one step the unknown matrices enter linearly, so model and box come out of one linear
    program, :math:`\\min \\sum_i s_i` subject to
    :math:`|x^+ - A x - B u - a| \\le s` for every transition. The number of decision variables is
    then :math:`d = n_x (n_x + n_u + 2)`, and the probability statement of
    :meth:`ConformantModel.guarantee` holds without a split of the data, provided that the
    solution is unique (R-0153, item 7)."""
    X, U, Xn = (np.asarray(V, float) for V in (X, U, Xn))
    X, U, Xn = (V[:, None] if V.ndim == 1 else V for V in (X, U, Xn))
    if not (len(X) == len(U) == len(Xn) and X.ndim == U.ndim == 2 and X.shape == Xn.shape):
        raise ValueError("X, U, Xn need one row per transition, and X and Xn the same shape")
    if not all(np.all(np.isfinite(V)) for V in (X, U, Xn)):
        raise ValueError("the transitions must be finite")
    # centred and scaled columns, so that large offsets do not hide the model
    V = np.hstack([X, U])
    mid = V.mean(axis=0) if len(V) else np.zeros(V.shape[1])
    spread = _units(V - mid)
    Z = np.hstack([(V - mid) / spread, np.ones((len(X), 1))])
    n, q = X.shape[1], Z.shape[1]
    # rounding of the data itself: a direction with less spread than this is not measured
    noise = np.finfo(float).eps * max(Z.shape) * max(1.0, np.max(np.abs(V) / spread, initial=0.0))
    start, _, rank, _ = np.linalg.lstsq(Z, Xn, rcond=min(noise, 0.5))
    if rank < q or noise >= 0.5:
        raise TooFewSamples("the transitions do not determine a linear model")
    rest = Xn - Z @ start
    theta, s = start.copy(), np.abs(rest).max(axis=0)
    size = np.abs(Z).max(axis=0)
    one = np.ones((len(Z), 1))
    A_ub = np.block([[Z / size, -one], [-Z / size, -one]])
    for j in range(n):
        # corrections of the least-squares model, in units of its largest error
        if s[j] == 0.0:
            continue
        e = rest[:, j] / s[j]
        v = _linprog(
            np.r_[np.zeros(q), 1.0], A_ub=A_ub, b_ub=np.r_[e, -e],
            bounds=[(None, None)] * q + [(0, None)],
        )  # fmt: skip
        better = start[:, j] + v[:q] / size * s[j]
        error = np.abs(Xn[:, j] - Z @ better).max()
        if error < s[j]:
            theta[:, j], s[j] = better, error
    theta[:-1] /= spread[:, None]
    theta[-1] -= mid @ theta[:-1]
    s = np.maximum(s, np.abs(Xn - V @ theta[:-1] - theta[-1]).max(axis=0))  # rounding
    A, B, a = theta.T[:, :n], theta.T[:, n:-1], theta.T[:, -1]
    # the next state as the output of a single step; only the disturbance is uncertain
    model = LinearModel(np.eye(n), np.zeros((n, n)), A, np.eye(n), b=a)
    W = ConformantModel(
        model, "reachset", np.zeros((n, 0)), np.eye(n), np.zeros(0), s, np.zeros(n), np.zeros(n),
        float(s.sum()), len(X), n * (q + 1), True, True,
    )  # fmt: skip
    return StepOracle(A, B, a, W, beta)


# ------------------------------------------------------------------------ linearisation errors


@dataclass(frozen=True, eq=False)
class ErrorBounds:
    """Boxes for the model errors that pay for the linearisation (:func:`error_bounds`), per run
    and step: ``x_lo, x_hi`` (M, N, n_x) for :math:`e_x`, ``y_lo, y_hi`` (M, N, n_y) for
    :math:`e_y`. ``radius`` (M, N, n_y): half widths of a box around the nominal output that
    contains every output of the nonlinear model with these errors."""

    x_lo: np.ndarray
    x_hi: np.ndarray
    y_lo: np.ndarray
    y_hi: np.ndarray
    radius: np.ndarray


def error_bounds(identified: ConformantModel, x0, u) -> ErrorBounds:
    """The sets :math:`E = -\\hat L` for the nominal runs from ``x0`` with inputs ``u``
    ([luetzow2026datadriven], eqs. (11), (29) to (31) with second-order remainders). For the
    simulation relation call it with every measured state as a first state and one input each.

    Step by step: the deviation of (state, input) lies in a box of radius r around the nominal
    point; the remainder :math:`\\frac12 p^\\top H p` over that box follows from the bounds on
    the second derivatives; error and remainder together move the next state by at most the
    width of the remainder's box. Raises OverflowError when the boxes grow without bound (the
    source reports the same for its robot)."""
    model = identified.model
    if not isinstance(model, SmoothModel) or model.hessian_bounds is None:
        raise ValueError("needs a SmoothModel with hessian_bounds (a linear model has no error)")
    if identified.centre.any():
        raise ValueError("needs centres 0 (move the nominal states and inputs instead)")
    x0, u = np.asarray(x0, float), np.asarray(u, float)
    n, m, p = model.dims
    M, N = u.shape[:2]
    Gu = identified.Gu * identified.scales_u
    GU = np.abs(Gu).sum(axis=1)
    S = np.broadcast_to(identified.Gx * identified.scales_x, (M, n, identified.Gx.shape[1]))
    out = [np.zeros((M, N, k)) for k in (n, n, p, p, p)]
    paid = []  # propagation matrices of the errors so far, and the widths of their boxes
    x = x0
    for k in range(N):
        reach = np.abs(S).sum(axis=2) + sum((np.abs(P) @ w[:, :, None])[:, :, 0] for P, w in paid)
        r = np.hstack([reach, np.broadcast_to(GU, (M, m))])
        if not np.all(np.isfinite(r)) or r.max() > 1e12:
            raise OverflowError(f"the enclosure of the linearisation errors diverges at step {k}")
        z = np.hstack([x, u[:, k]])
        Hlo, Hhi = (np.asarray(H, float) for H in model.hessian_bounds(z - r, z + r))
        lo, hi = _remainder(Hlo, Hhi, r)
        A, B, C, D = model.jacobians(x, u[:, k])
        width = hi - lo
        out[0][:, k], out[1][:, k] = -hi[:, :n], -lo[:, :n]
        out[2][:, k], out[3][:, k] = -hi[:, n:], -lo[:, n:]
        out[4][:, k] = (
            np.abs(C @ S).sum(axis=2)
            + np.abs(D @ Gu).sum(axis=2)
            + sum((np.abs(C @ P) @ w[:, :, None])[:, :, 0] for P, w in paid)
            + width[:, n:]
        )
        BG = np.broadcast_to(B @ Gu, (M, n, Gu.shape[1]))
        S = np.concatenate([A @ S, BG], axis=2)
        paid = [(A @ P, w) for P, w in paid]
        paid.append((np.broadcast_to(np.eye(n), (M, n, n)), width[:, :n]))
        x = model.step(x, u[:, k])
    return ErrorBounds(*out)


def _remainder(Hlo, Hhi, r):
    """Bounds of p' H p / 2 for |p| <= r and H in [Hlo, Hhi], per output (k, o)."""
    size = np.maximum(np.abs(Hlo), np.abs(Hhi))
    rr = r[:, :, None] * r[:, None, :]
    diag = np.einsum("...ii->...i", size)
    off = np.einsum("koij,kij->ko", size, rr) - np.einsum("koi,ki->ko", diag, r**2)
    dlo = np.minimum(np.einsum("...ii->...i", Hlo), 0.0)
    dhi = np.maximum(np.einsum("...ii->...i", Hhi), 0.0)
    lo = np.einsum("koi,ki->ko", dlo, r**2) - off
    hi = np.einsum("koi,ki->ko", dhi, r**2) + off
    return 0.5 * lo, 0.5 * hi


def witness(identified: ConformantModel, runs: Runs, m: int = 0, execution: int = 0) -> dict:
    """One run of the **nonlinear** model that shows conformance to recorded run ``m`` in the
    sense of ``"trace"`` ([luetzow2026datadriven], Thm. 2 and its proof): the deviations of the
    first state and of the inputs that reproduce the outputs in the linearised model, and the
    errors ``e_x, e_y`` that cancel the linearisation errors along the way. Raises ValueError
    when the linearised model does not conform to the run, and RuntimeError when the solver finds
    no deviations that reproduce it up to 1e-8 of its largest deviation in every output.

    Returns ``x`` (N + 1, n_x), ``u`` (N, n_u), ``e_x``, ``e_y`` and ``y``."""
    model = identified.model
    if isinstance(model, InputOutputModel):
        raise ValueError("needs a state-space model (an input-output model has no first state)")
    con = conditions(model, runs[[m]], "trace", identified.Gx, identified.Gu)
    G = con.G[0] * identified.scales[con.factor]
    d = con.d[execution] - con.Q[0] @ identified.centre
    d = np.where(np.abs(d) <= con.rounding[execution], 0.0, d)
    size = np.maximum(np.abs(d), np.abs(G).sum(axis=1))
    size = np.where(size > 0, size, 1.0)
    # the deviations decide how exact the answer must be; the sets may be much larger
    largest = np.abs(d.reshape(-1, model.dims[2])).max(axis=0)
    largest = np.tile(np.where(largest > 0, largest, np.inf), len(d) // len(largest))
    missed = np.inf
    for unit in (np.minimum(size, largest), size):
        t, beta = _gauge_lp(G / unit[:, None], d / unit, factors=True)
        if t <= 1 + 1e-7:
            for _ in range(3):  # take off what the solver left, with the factors that have room
                room = np.maximum(1 - np.abs(beta), 0.0)
                rows = np.minimum(size, largest)[:, None]
                fix = np.linalg.lstsq(G * room / rows, (d - G @ beta) / rows[:, 0], rcond=1e-12)[0]
                beta = beta + room * np.clip(fix, -1, 1)
            miss = (np.abs(G @ beta - d) / np.where(np.isfinite(largest), largest, size)).max()
            if miss < missed:
                missed, v = miss, beta
    if not np.isfinite(missed):
        raise ValueError("the linearised model does not reproduce this run")
    if missed > 1e-8:
        raise RuntimeError(
            "no deviations found that reproduce this run accurately enough (outputs of extremely "
            "different sizes?)"
        )
    qx, qu = identified.Gx.shape[1], identified.Gu.shape[1]
    N = runs.u.shape[1]
    dx = identified.centre_x + (identified.Gx * identified.scales_x) @ v[:qx]
    du = identified.centre_u + v[qx:].reshape(N, qu) @ (identified.Gu * identified.scales_u).T
    xbar = runs.x0[[m]]
    x, xs, ex, ey, ys = xbar + dx, [xbar[0] + dx], [], [], []
    for k in range(N):
        ub = runs.u[[m], k]
        u = ub + du[k]
        A, B, C, D = (J[0] for J in model.jacobians(xbar, ub))
        yl = model.output(xbar, ub) + C @ (x - xbar)[0] + D @ du[k]
        xl = model.step(xbar, ub) + A @ (x - xbar)[0] + B @ du[k]
        ey.append((yl - model.output(x, u))[0])
        ex.append((xl - model.step(x, u))[0])
        ys.append(yl[0])
        x, xbar = xl, model.step(xbar, ub)
        xs.append(x[0])
    return {
        "x": np.array(xs), "u": runs.u[m] + du, "e_x": np.array(ex), "e_y": np.array(ey),
        "y": np.array(ys),
    }  # fmt: skip


# --------------------------------------------------------------------------- unknown parameters


def fit_parameters(family: Callable, p0, runs: Runs, loss: str = "max", centre=None, **options):
    """Parameters p of ``family(p)`` (a nominal model) that make the prediction errors small,
    before :func:`identify` finds the sets ([luetzow2026reachset], Alg. 3, "GraySeq").

    ``loss``: ``"max"`` adds, over runs, steps and outputs, the largest error among the
    executions of a run ([luetzow2026reachset], eq. (24), a lower bound on the cost of
    :func:`identify` for these parameters with unit weights); ``"squares"`` adds the squared
    errors (eq. (25)). ``centre(p)``: centres (c_x, c_u) added to the first state and inputs, when
    they are unknown too.
    Local search from ``p0``: least squares first, then for ``"max"`` a sequence of linear
    programs on the largest errors. It can end in a wrong local minimum; try several ``p0`` when
    the sets come out large. Returns the parameters; data used here must not be used again
    by :func:`identify` if its probability statement is wanted."""
    from scipy.optimize import least_squares

    if loss not in ("max", "squares"):
        raise ValueError("loss must be 'max' or 'squares'")
    p0 = np.asarray(p0, float)

    def errors(p):
        model = family(p)
        n, m, _ = model.dims
        c = np.zeros(n + m) if centre is None else np.asarray(centre(p), float).reshape(n + m)
        M, S, N, q = runs.y.shape
        if isinstance(model, InputOutputModel):
            first = runs.y.reshape(M * S, N, q)[:, : model.order]
            u = np.repeat(runs.u, S, axis=0)
        else:
            first, u = runs.x0 + c[:n], runs.u
        try:
            ref, k0 = _nominal_outputs(model, first, u + c[n:])
        except FloatingPointError:
            return None
        ref = ref.reshape(M, -1, N - k0, q)
        return np.moveaxis(runs.y[:, :, k0:] - ref, 1, -1)  # (M, K, q, S)

    e0 = errors(p0)
    if e0 is None:
        raise ValueError("the model with the first parameters diverges on the runs")
    shape, bad = e0.shape, 1e3 * (np.abs(e0).max() + 1.0)

    def flat(p):
        e = errors(p)
        return np.full(e0.size, bad) if e is None else np.clip(e, -bad, bad).ravel()

    p = least_squares(flat, p0, **options).x
    return p if loss == "squares" else _least_max(flat, p, shape)


def _nominal_outputs(model, first, u):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if isinstance(model, InputOutputModel):
            o = model.order
            Y = np.concatenate([first, np.zeros((len(u), u.shape[1] - o, model.n_y))], axis=1)
            for k in range(o, u.shape[1]):
                Y[:, k] = model.h(Y[:, k - 1 :: -1][:, :o], u[:, k::-1][:, : o + 1])
            return Y[:, o:], o
        x, out = np.asarray(first, float), []
        for k in range(u.shape[1]):
            out.append(model.output(x, u[:, k]))
            x = model.step(x, u[:, k])
        return np.stack(out, axis=1), 0


def _least_max(flat, p, shape, rounds: int = 30):
    """Minimise the sum of the largest errors by linear programs in a trust region: the errors
    are linearised at p, each step must lower the true sum."""
    from scipy import sparse

    groups, S = int(np.prod(shape[:-1])), shape[-1]

    def value(e):
        return float(np.abs(e).reshape(groups, S).max(axis=1).sum())

    e = flat(p)
    best, radius = value(e), 0.1 * (1.0 + np.abs(p))
    group = np.repeat(np.arange(groups), S)
    pick = sparse.csr_matrix((-np.ones(groups * S), (np.arange(groups * S), group)))
    for _ in range(rounds):
        h = 1e-6 * (1.0 + np.abs(p))
        J = np.stack(
            [(flat(p + d) - flat(p - d)) / (2 * d.sum()) for d in np.diag(h)], axis=1
        )  # fmt: skip
        A = sparse.vstack([sparse.hstack([J, pick]), sparse.hstack([-J, pick])], format="csr")
        bounds = [(-r, r) for r in radius] + [(0, None)] * groups
        try:
            v = _linprog(
                np.r_[np.zeros(len(p)), np.ones(groups)], A_ub=A, b_ub=np.r_[-e, e], bounds=bounds
            )
        except (RuntimeError, ValueError):
            break
        new = p + v[: len(p)]
        e_new = flat(new)
        if value(e_new) < best * (1 - 1e-9):
            gain = best - value(e_new)
            p, e, best = new, e_new, value(e_new)
            radius = radius * 1.5
            if gain < 1e-7 * best:
                break
        else:
            radius = radius / 4
            if np.all(radius < 1e-9 * (1.0 + np.abs(p))):
                break
    return p
