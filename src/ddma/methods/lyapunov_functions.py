"""Lyapunov functions for nonlinear systems in discrete time: from which states do runs settle at a
point? (roadmap M4.47; Giesl and Hafstein 2014, `giesl2014computation`; Li, Hafstein and Kellett
2015, `li2015computation`; Serry et al. 2025, `serry2025safe`; theory register R-0328.)

The point is 0, an equilibrium: :math:`f(0) = 0` (with the input 0). Two functions, one after the
other:

1. :func:`find_lyapunov`: near 0 the system is almost linear. The quadratic function of its linear
   part (and, on request, a feedback :math:`u = K x`) also works for the nonlinear system, up to
   some level, which is found by trying levels.
2. :func:`settling_region`: farther away one ellipsoid is a bad shape. A continuous function that is
   affine on each simplex of a mesh (:class:`MeshFunction`) can have any shape. It brings runs from
   a large region into the first ellipsoid, where the first function takes over
   (`serry2025safe`, Prop. 14, does this with a neural network as the second function).

The values at the corners of the mesh come from short runs (:func:`run_values`, after Massera's
sum, `li2015computation`, Sec. 3) or from one linear program (:func:`linear_program_function`,
`giesl2014computation`, Def. 2.8, and `li2015computation`, Thm. 2.8, outside a small set around 0).
Both papers prove their function by inequalities at the corners of the simplices, with an error term
that grows with the size of the simplices. Here :func:`ddma.core.check_certificate` proves it, by
boxes that are cut where the margin is small, so that the proof does not need a finer mesh."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import (
    AffineFeedback,
    Box,
    Certificate,
    CertificateNotProven,
    Decrease,
    Guarantee,
    Quadratic,
    as_polytope,
    check_certificate,
)
from .invariant_ellipsoids import _lyapunov, _radius, _riccati, _short_form, _short_gain

__all__ = [
    "MeshFunction",
    "SettlingRegion",
    "find_lyapunov",
    "linear_program_function",
    "run_values",
    "settling_region",
]


# ---------------------------------------------------------------- functions on a mesh of simplices


def _places(shape) -> np.ndarray:
    """How far the index into the flattened array moves per step in each coordinate."""
    return np.array([math.prod(shape[i + 1 :]) for i in range(len(shape))], int)


class MeshFunction:
    """A continuous function that is affine on each simplex of a mesh around 0.

    The mesh: grid points with the spacing ``step`` (one number, or one per coordinate), from
    ``-below`` to ``above`` spacings (whole numbers per coordinate, 0 is a grid point). Each grid
    cell is cut into :math:`n!` simplices, mirrored so that the cut starts at the corner nearest
    to 0 (`giesl2014computation`, Def. 2.5: the standard triangulation). ``values``: one number per
    grid point, an array of shape ``below + above + 1``."""

    def __init__(self, step, below, above, values):
        self.values = np.array(values, float)
        n = self.values.ndim
        self.step = np.broadcast_to(np.asarray(step, float), (n,)).copy()
        self.below = np.broadcast_to(np.asarray(below, int), (n,)).copy()
        self.above = np.broadcast_to(np.asarray(above, int), (n,)).copy()
        if np.any(self.below < 0) or np.any(self.above < 0) or np.any(self.below + self.above < 1):
            raise ValueError("below and above must be >= 0, with at least one cell per coordinate")
        if not (np.all(np.isfinite(self.step)) and np.all(self.step > 0)):
            raise ValueError("step must be positive")
        if self.values.shape != tuple(self.below + self.above + 1):
            raise ValueError("values needs one number per grid point")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("the values must be finite")
        self.values.setflags(write=False)
        self._tables: dict = {}

    @classmethod
    def over(cls, box, step) -> MeshFunction:
        """The function 0 on a mesh that covers ``box`` (with 0 inside). A spacing that fits a
        whole number of times up to rounding is made a little longer, so that nothing of the box is
        left out."""
        lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
        if not (np.all(np.isfinite(np.r_[lo, hi])) and np.all(lo <= 0) and np.all(hi >= 0)):
            raise ValueError("the box must be bounded and contain 0")
        h = np.broadcast_to(np.asarray(step, float), lo.shape)
        below, above = (np.ceil(e / h - 1e-9).astype(int) for e in (-lo, hi))
        h = np.where((below * h < -lo) | (above * h < hi), h * (1 + 2e-9), h)
        return cls(h, below, above, np.zeros(tuple(below + above + 1)))

    def with_values(self, values) -> MeshFunction:
        """The same mesh with other values (one per grid point, in the order of
        :meth:`points`)."""
        return MeshFunction(
            self.step, self.below, self.above, np.reshape(values, self.values.shape)
        )

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return len(self.step)

    @property
    def box(self) -> Box:
        """The box that the mesh fills."""
        return Box(-self.below * self.step, self.above * self.step)

    def points(self) -> np.ndarray:
        """The grid points as rows, in the order of ``values.reshape(-1)``."""
        axes = [np.arange(-b, a + 1) * h for a, b, h in zip(self.above, self.below, self.step)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, self.dim)

    def weights(self, x) -> tuple:
        """``(index, weight)`` of shape ``(rows, n + 1)``: every point as a mean of the corners of
        its simplex (index into ``values.reshape(-1)``); index -1 outside the mesh."""
        y = np.atleast_2d(np.asarray(x, float)) / self.step
        sign = np.where(y < 0, -1, 1)
        y = np.abs(y)
        most = np.where(sign < 0, self.below, self.above)
        inside = np.all(y <= most * (1 + 1e-14), axis=1)  # the quotient is rounded
        y = np.minimum(y, most)
        whole = np.clip(np.floor(np.where(inside[:, None], y, 0)), 0, np.maximum(most - 1, 0))
        part = np.where(inside[:, None], y, 0) - whole
        order = np.argsort(-part, axis=1, kind="stable")
        rank = np.take_along_axis(part, order, axis=1)
        weight = -np.diff(np.hstack([np.ones((len(y), 1)), rank, np.zeros((len(y), 1))]), axis=1)
        place = _places(self.values.shape)
        at = (sign * whole + self.below).astype(int) @ place
        moves = np.take_along_axis(sign * place, order, axis=1).astype(int)
        index = at[:, None] + np.hstack([np.zeros((len(y), 1), int), np.cumsum(moves, axis=1)])
        index = np.where(weight > 0, index, at[:, None])  # a corner outside has the weight 0
        return np.where(inside[:, None], index, -1), weight

    def __call__(self, x):
        """Values on rows (a number for one point); ``inf`` outside the mesh."""
        index, weight = self.weights(x)
        out = np.sum(weight * self.values.reshape(-1)[index], axis=1)
        out = np.where(index[:, 0] < 0, np.inf, out)
        return out if np.ndim(x) > 1 else float(out[0])

    def _table(self, kind, size: tuple) -> np.ndarray:
        """Largest entries over windows of ``2 ** size`` entries per coordinate."""
        if (kind, size) in self._tables:
            return self._tables[kind, size]
        if any(size):
            i = next(j for j, k in enumerate(size) if k)
            less = tuple(k - (j == i) for j, k in enumerate(size))
            T, shift = self._table(kind, less), 1 << (size[i] - 1)
            a = [slice(None)] * self.dim
            b = list(a)
            a[i], b[i] = slice(None, -shift), slice(shift, None)
            out = np.maximum(T[tuple(a)], T[tuple(b)])
        elif kind == "high":
            out = self.values
        elif kind == "low":
            out = -self.values
        else:  # the largest slope in coordinate `kind` on each cell
            d = np.abs(np.diff(self.values, axis=kind)) / self.step[kind]
            for j in range(self.dim):
                if j != kind:
                    a, b = [slice(None)] * self.dim, [slice(None)] * self.dim
                    a[j], b[j] = slice(None, -1), slice(1, None)
                    d = np.maximum(d[tuple(a)], d[tuple(b)])
            out = d
        self._tables[kind, size] = out
        return out

    def _most(self, kind, first, last) -> np.ndarray:
        """Per row the largest entry of a table with indices from ``first`` to ``last``."""
        size = np.floor(np.log2(last - first + 1) + 1e-12).astype(int)
        out = np.empty(len(first))
        for s in np.unique(size, axis=0):
            rows = np.flatnonzero(np.all(size == s, axis=1))
            T = self._table(kind, tuple(int(k) for k in s))
            ends = (first[rows], last[rows] - (1 << s) + 1)
            parts = [
                T[tuple(ends[pick[j]][:, j] for j in range(self.dim))]
                for pick in itertools.product((0, 1), repeat=self.dim)
            ]
            out[rows] = np.max(parts, axis=0)
        return out

    def bounds(self, lo, hi) -> tuple:
        """Per row ``(low, high)`` with ``low`` :math:`\\le V \\le` ``high`` on the box: the better
        of the values at the corners of all cells it touches, and the value at its centre with the
        largest slopes there. ``(-inf, inf)`` for a box that is not inside the mesh."""
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        box = self.box
        inside = np.all((lo >= box.lo) & (hi <= box.hi) & (lo <= hi), axis=1)
        out_lo, out_hi = np.full(len(lo), -np.inf), np.full(len(lo), np.inf)
        if not inside.any():
            return out_lo, out_hi
        a, b = lo[inside], hi[inside]
        cells = np.array(self.values.shape) - 1
        # one cell more where a rounding error could have moved the end over a grid point
        first = np.floor(a / self.step * (1 - 1e-14 * np.sign(a)) - 1e-14).astype(int) + self.below
        last = np.ceil(b / self.step * (1 + 1e-14 * np.sign(b)) + 1e-14).astype(int) + self.below
        first = np.clip(first, 0, cells - 1)
        last = np.maximum(np.clip(last, 1, cells), first + 1)
        low, high = -self._most("low", first, last), self._most("high", first, last)
        mid = 0.5 * (a + b)
        rad = np.maximum(b - mid, mid - a) * (1 + 1e-15)
        most = np.stack([self._most(i, first, last - 1) for i in range(self.dim)], axis=1)
        size = np.maximum(np.abs(low), np.abs(high))
        far = np.sum(most * (rad + 1e-15 * (np.abs(mid) + self.step)), axis=1) * (1 + 1e-14)
        far = far + 1e-14 * (self.dim + 2) * size
        at = self(mid)
        far = np.where(np.isfinite(at), far, np.inf)
        at = np.where(np.isfinite(at), at, 0.0)
        out_lo[inside], out_hi[inside] = np.maximum(low, at - far), np.minimum(high, at + far)
        return out_lo, out_hi

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "mesh_function", "step": self.step.tolist(), "below": self.below.tolist(),
                "above": self.above.tolist(), "values": self.values.tolist()}  # fmt: skip


# ----------------------------------------------------------------------- a function near the point


def _closed_step(system, K):
    zero = np.zeros((1, system.n_u))

    def step(x):
        return system.step(x, x @ K.T if system.n_u else np.repeat(zero, len(x), axis=0))

    return step


def _linear_part(system) -> tuple:
    """The slopes ``(A, B)`` at 0."""
    zero = np.zeros((1, system.n_x + system.n_u))
    a, b = system.slope_box(zero, zero)
    return tuple(np.hsplit(0.5 * (a[0] + b[0]), [system.n_x]))


def _gain_of(c: Certificate) -> np.ndarray:
    """The matrix of the feedback of a certificate, without rows for a system without inputs."""
    F = c.problem.controller
    return np.zeros((c.problem.system.n_u, c.problem.n)) if F is None else F.K


def _controller(system, K):
    return AffineFeedback(K) if system.n_u else None


def _broken_level(system, V, K, kappa, c, points) -> float:
    """The smallest V at one of the points where :math:`V^+ \\le \\kappa V + c` fails: no larger
    level can be proven, so it need not be tried."""
    v, after = V(points), V(_closed_step(system, K)(points))
    broken = after > kappa * v + c + 1e-9 * np.abs(v)
    return float(np.min(v[broken], initial=np.inf))


#: shares of the level that a sample does not refute, tried one after the other
_SHARES = (0.999, 0.98, 0.94, 0.88, 0.8, 0.7, 0.55, 0.4, 0.25, 0.1, 0.03, 1e-2, 1e-3, 1e-5, 1e-8)


def find_lyapunov(
    system, kappa: float | None = None, controller=None, *, design: bool = False, weight=None,
    max_boxes: int = 40_000,
) -> Certificate:  # fmt: skip
    """:math:`V = x^\\top P x` with :math:`V^+ \\le \\kappa V` on a level set around 0 that is as
    large as was found, so that every run from it settles at 0
    (:meth:`~ddma.core.Certificate.settles_at`).

    ``system``: a :class:`~ddma.core.PolynomialSystem` or a :class:`~ddma.core.SystemWithSlopes`
    with :math:`f(0, 0) = 0`. ``controller``: a matrix :math:`K` for :math:`u = K x`; without one,
    a system with inputs gets :math:`u = 0`. ``design=True``: a gain is searched for, with little
    :math:`|x|^2 + |u|^2 / 1000`, each coordinate relative to the size of its range. ``weight``:
    :math:`Q` in :math:`P = A^\\top P A / \\kappa + Q` for the linear part :math:`A` of the closed
    loop, default 1 over the squared size of the range of each state, so that the units do not
    matter. ``kappa``: default three values between the smallest possible one and 1, of
    which the largest level set (by volume) is kept. ``max_boxes``: for each check.

    P is scaled so that the largest level set inside the state set, with inputs that the system has,
    has the level 1. The level of the result is at most that. A level for which a random state
    breaks the inequality is not tried."""
    if not callable(getattr(system, "slope_box", None)):
        raise TypeError("give a PolynomialSystem or a SystemWithSlopes")
    if system.n_w:
        raise ValueError("with a disturbance no run settles at a point: see settles()")
    if not system.rests_at_zero():
        raise ValueError("0 must be an equilibrium: choose the coordinates so that f(0, 0) = 0")
    n, m = system.n_x, system.n_u
    A, B = _linear_part(system)
    wide = _ranges(system.state_space, n)
    if design:
        if not m or controller is not None:
            raise ValueError("design needs a system with an input and no controller")
        K = _design(A, B, wide, _ranges(system.input_space, m), kappa)
    else:
        K = np.zeros((m, n)) if controller is None else np.asarray(controller, float).reshape(m, n)
    F = A + B @ K
    rho = _radius(F) ** 2
    factors = [1 - q * (1 - rho) for q in (0.5, 0.2, 0.05)] if kappa is None else [float(kappa)]
    if not all(rho < k < 1 for k in factors):
        raise CertificateNotProven(
            f"the linear part has the factor {rho:.6g}: with kappa = {factors[0]:g} no quadratic "
            "function shows that runs near 0 settle there"
        )
    Q = np.diag(wide**-2.0) if weight is None else np.asarray(weight, float)
    plans = []
    for k in factors:
        V = _scaled(system, _lyapunov((F / math.sqrt(k)).T, Q), K)
        r = np.sqrt(np.diag(np.linalg.inv(V.M)))
        points = np.random.default_rng(0).uniform(-r, r, (20_000, n))
        top = min(1.0, _broken_level(system, V, K, k, 0.0, points[V(points) <= 1]))
        plans.append((-(top ** (n / 2)) / math.sqrt(np.linalg.det(V.M)), k, V, top))
    best, size = None, 0.0
    for volume, k, V, top in sorted(plans, key=lambda plan: plan[:2]):
        for share in _SHARES:
            if best is not None and -volume * share ** (n / 2) <= size:
                break
            c = _attempt(system, V, Decrease(k, level=share * top), _controller(system, K),
                         "slopes", max_boxes)  # fmt: skip
            if c is not None:
                best, size = c, -volume * share ** (n / 2)
                break
    if best is None:
        raise CertificateNotProven("no level set around 0 was proven")
    return best


def _ranges(S, size: int) -> np.ndarray:
    """Per coordinate the largest distance to 0 in a set, 1 where it has no limit."""
    hull = as_polytope(S).box_hull()
    r = np.maximum(np.abs(np.asarray(hull.lo, float)), np.abs(np.asarray(hull.hi, float)))
    return np.where(np.isfinite(r) & (r > 0), r, 1.0).reshape(size)


def _design(A, B, wide, inputs, kappa) -> np.ndarray:
    """A gain for the linear part; for slow parts that no input reaches, with a larger factor."""
    n, m = B.shape
    C = np.vstack([np.diag(1 / wide), np.zeros((m, n))])
    D = np.vstack([np.zeros((n, m)), math.sqrt(1e-3) * np.diag(1 / inputs)])
    for factor in (0.9, 0.97, 0.99, 0.999, 1.0) if kappa is None else (float(kappa),):
        try:
            K = _riccati(A, B, C, D, factor)[1]
        except np.linalg.LinAlgError:
            continue
        if np.all(np.isfinite(K)):
            return _short_gain(K)
    raise CertificateNotProven("no gain was found for the linear part")


def _attempt(system, V, decrease, controller, rule, max_boxes) -> Certificate | None:
    try:
        return check_certificate(system, V, decrease, controller, rule=rule, max_boxes=max_boxes)
    except CertificateNotProven:
        return None


def _scaled(system, P, K) -> Quadratic:
    """``P`` times the number for which the level 1 just touches the state set or the limits of
    the input."""
    X, worst = np.linalg.inv(P), 0.0
    limits = [(system.state_space, np.eye(len(P)))]
    if system.n_u:
        limits.append((system.input_space, K))
    for S, G in limits:
        S = as_polytope(S)
        keep = np.isfinite(S.k)
        rows = S.H @ G
        still = ~np.any(rows, axis=1)  # an input that does not move only has to be allowed
        if np.any(S.H_eq @ G) or np.any(S.k_eq) or np.any(S.k < 0):
            raise ValueError("0 must lie inside the state set and the input set")
        keep &= ~still
        if np.any(S.k[keep] <= 0):
            raise ValueError("0 must lie inside the state set and the input set")
        rows = rows[keep]
        size = np.einsum("ij,jk,ik->i", rows, X, rows) / S.k[keep] ** 2
        worst = max(worst, float(np.max(size, initial=0.0)))
    if not worst > 0:
        raise ValueError("the state set must be bounded")
    return Quadratic(_short_form(P * worst * (1 + 1e-6)))


# ----------------------------------------------------------------------- values at the grid points


def run_values(step, points, kappa: float, V, steps: int = 2000, cap: float = 1e6) -> np.ndarray:
    """:math:`\\sum_{k < N} \\kappa^{-k} V(x_k)^{1/2}` along the run from each point: Massera's sum
    (`li2015computation`, Sec. 3) with a weight. Each step of a run takes away the first term and
    multiplies the rest by :math:`\\kappa`, so :math:`W^+ \\le \\kappa W` up to the last term
    [elementary]. ``step``: the closed loop on rows. ``steps``: the largest number of terms; a sum
    ends when its terms are small. Runs that go far away get the value ``cap``."""
    x = np.array(points, float)
    total, alive = np.zeros(len(x)), np.ones(len(x), bool)
    for k in range(steps):
        term = kappa**-k * np.sqrt(np.maximum(V(x[alive]), 0.0))
        total[alive] += term
        going = np.any(term > 1e-6 * total[alive])
        alive &= total < cap
        if not (going and alive.any()):
            break
        x[alive] = step(x[alive])
        far = ~np.all(np.abs(x) < 1e100, axis=1)
        x[far], alive = 0.0, alive & ~far
    return np.where(alive, np.minimum(total, cap), cap)


def linear_program_function(
    system,
    mesh: MeshFunction,
    near: Certificate,
    hole: float,
    *,
    rate: float = 0.05,
    region=None,
    error: float = 1.0,
) -> MeshFunction:
    """A function on the mesh from a linear program after `giesl2014computation`, Def. 2.8,
    in the form of `li2015computation`, Thm. 2.8, that leaves out a set around 0.

    Unknown are the values :math:`V_x \\ge |x|_P` with :math:`|x|_P = (x^\\top P x)^{1/2}` from
    ``near``, and the largest slope :math:`C` along a coordinate, which is made small. For every
    simplex that has a corner with :math:`|x|_\\infty` above ``hole`` and lies in the box ``region``
    (default: all from whose corners one step stays in the mesh), at each corner :math:`x`:

    .. math:: V(f(x)) - V_x + C\\, e \\le -\\text{rate} \\cdot |x|_P,

    where :math:`e` is the sum over all entries of the slopes of :math:`f` on the box around the
    simplex, each with its largest size and times the side of the box. Inside the simplex
    :math:`f` differs from its value at a corner by at most :math:`e` in the sum of the coordinates,
    so the inequality without the error term holds in the whole simplex if :math:`f` maps it into
    the mesh [elementary; the papers bound the same difference with the diameter]. ``error``: a
    factor on :math:`e`; with less than 1 the program is only a proposal, which is enough here,
    because :func:`settling_region` proves the function in another way. ``mesh`` gives
    the grid, its values are not used. The controller of ``near`` closes the loop. Raises
    :class:`~ddma.core.CertificateNotProven` when the program has no solution."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, vstack

    K, V = _gain_of(near), near.V
    n, X = mesh.dim, mesh.points()
    N = len(X)
    at, weight = mesh.weights(_closed_step(system, K)(X))
    corners = _simplices(mesh)
    box = X[corners]
    lo, hi = box.min(axis=1), box.max(axis=1)
    keep = np.max(np.abs(box), axis=(1, 2)) > hole * (1 + 1e-6)
    if region is None:
        keep &= np.all(at[corners][:, :, 0] >= 0, axis=1)
    else:
        room = 1e-6 * mesh.step
        keep &= np.all((lo >= region.lo - room) & (hi <= region.hi + room), axis=1)
        if np.any(at[corners[keep]][:, :, 0] < 0):
            raise ValueError("one step from the region leaves the mesh")
    if not keep.any():
        raise ValueError("no simplex is left between the hole and the region")
    size = np.sqrt(np.maximum(V(X), 0.0))
    lo, hi, corners = lo[keep], hi[keep], corners[keep]
    room = error * np.einsum("kij,kj->k", _largest_slopes(system, K, lo, hi), hi - lo)
    # per grid point only the largest error term of the simplices around it matters
    most = np.full(N, -np.inf)
    np.maximum.at(most, corners.ravel(), np.repeat(room, n + 1))
    use = np.flatnonzero(np.isfinite(most))
    k = len(use)
    rows = np.r_[np.repeat(np.arange(k), n + 1), np.arange(k), np.arange(k)]
    cols = np.r_[at[use].ravel(), use, np.full(k, N)]
    entries = np.r_[weight[use].ravel(), -np.ones(k), most[use]]
    fall = coo_matrix((entries, (rows, cols)), (k, N + 1))
    steep = _slope_rows(mesh)
    x = linprog(
        np.r_[np.zeros(N), 1.0],
        A_ub=vstack([fall, steep]).tocsr(),
        b_ub=np.r_[-rate * size[use], np.zeros(steep.shape[0])],
        bounds=[(s, None) for s in size] + [(0, None)],
        method="highs",
    )
    if x.status != 0:
        raise CertificateNotProven(f"the linear program has no solution: {x.message}")
    return mesh.with_values(x.x[:N])


def _largest_slopes(system, K, lo, hi) -> np.ndarray:
    """Per box of states the largest size of every slope of the closed loop."""
    n = system.n_x
    ends = [np.zeros((len(lo), system.n_u))] * 2
    if system.n_u:
        ends = AffineFeedback(K).bounds(lo, hi, np.zeros((len(lo), 0)), np.zeros((len(lo), 0)))
    a, b = system.slope_box(np.hstack([lo, ends[0]]), np.hstack([hi, ends[1]]))
    most = np.maximum(np.abs(a), np.abs(b))
    return most[:, :, :n] + most[:, :, n:] @ np.abs(K)


def _simplices(mesh: MeshFunction) -> np.ndarray:
    """Per simplex the index of its corners, in the order in which they are passed."""
    n, shape = mesh.dim, mesh.values.shape
    place = _places(shape)
    cells = np.stack(np.meshgrid(*[np.arange(s - 1) for s in shape], indexing="ij"), axis=-1)
    cells = cells.reshape(-1, n)
    negative = cells < mesh.below  # the cut starts at the corner nearest to 0
    start = ((cells + negative) @ place)[:, None]
    move = np.where(negative, -1, 1) * place
    paths = [np.cumsum(move[:, order], axis=1) for order in itertools.permutations(range(n))]
    return np.vstack([np.hstack([start, start + path]) for path in paths])


def _slope_rows(mesh: MeshFunction):
    """Rows for "along every edge of the grid the values differ by at most ``C`` times its length".
    The edges along a coordinate give the slopes of all simplices in this coordinate."""
    from scipy.sparse import coo_matrix

    N = mesh.values.size
    index = np.arange(N).reshape(mesh.values.shape)
    a, b, long = [], [], []
    for i, (s, h) in enumerate(zip(index.shape, mesh.step)):
        a.append(np.take(index, range(s - 1), axis=i).ravel())
        b.append(np.take(index, range(1, s), axis=i).ravel())
        long.append(np.full(len(a[-1]), h))
    a, b, long = np.concatenate(a), np.concatenate(b), np.concatenate(long)
    k = len(a)
    one, r, C = np.ones(k), np.arange(k), np.full(k, N)
    entries = np.r_[one, -one, -long, -one, one, -long]
    rows = np.r_[r, r, r, r + k, r + k, r + k]
    return coo_matrix((entries, (rows, np.r_[a, b, C, a, b, C])), (2 * k, N + 1))


# ----------------------------------------------------------------------- both, one after the other


@dataclass(frozen=True, eq=False)
class SettlingRegion:
    """What :func:`settling_region` returns: every run from a state with ``outer.V(x) <= level``
    settles at 0.

    ``near``: the certificate of the quadratic function around 0; ``outer``: the one of the function
    on the mesh; ``level``: its level; ``guarantee``: the statement about the runs. ``outer`` is
    None if nothing was proven on the mesh; then ``level`` and ``guarantee`` are those of
    ``near``."""

    near: Certificate
    outer: Certificate | None
    level: float
    guarantee: Guarantee

    def contains(self, x) -> Any:
        """Whether runs from ``x`` (one point or rows) are proven to settle at 0."""
        near = self.near.contains(x)
        if self.outer is None:
            return near
        far = self.outer.contains(x, self.level)
        return (far | near) if np.ndim(x) > 1 else bool(far or near)


def settling_region(
    system, near: Certificate | None = None, *, step=None, mesh: MeshFunction | None = None,
    kappa: float | None = None, max_boxes: int = 100_000,
) -> SettlingRegion:  # fmt: skip
    """A large region from which every run settles at 0.

    ``near``: the certificate around 0, default that of :func:`find_lyapunov`; its controller is
    used in the whole region. ``step``: the spacing of the mesh, default 1/40 of each side
    of the state box; or ``mesh``: a :class:`MeshFunction`, for example that of
    :func:`linear_program_function`, default the one of :func:`run_values`. ``kappa``: the factor in
    :math:`V^+ \\le \\kappa V + c` on the mesh, default several are tried and the largest region is
    kept (largest number of grid points). ``c`` is chosen so that runs come into the level set of
    ``near``. ``max_boxes``: for each check. If nothing is proven on the mesh, the region is the
    level set of ``near``, and ``outer`` is None."""
    if near is None:
        near = find_lyapunov(system)
    if near.problem.system is not system:
        raise ValueError("near is about another system")
    F = near.problem.controller
    closed = _closed_step(system, _gain_of(near))
    through = near._box_in_level_set()
    X = as_polytope(system.state_space).box_hull()
    A, B = _linear_part(system)
    slow = _radius(A + B @ _gain_of(near))
    factors = [1 - q * (1 - slow) for q in (0.8, 0.4, 0.1)] if kappa is None else [float(kappa)]
    if mesh is not None:
        if np.any(mesh.box.lo > X.lo) or np.any(mesh.box.hi < X.hi):
            raise ValueError("the mesh does not cover the state set: see MeshFunction.over")
        tries = [(mesh, k) for k in factors]
    else:
        side = np.asarray(X.hi, float) - X.lo
        grid = MeshFunction.over(X, side / 40 if step is None else step)
        points, tries = grid.points(), []
        for k in factors:
            tries.append((grid.with_values(run_values(closed, points, k, near.V, cap=1e4)), k))
    best, count = None, -1
    for V, k in tries:
        found = _largest_level(system, V, k, F, through, X, max_boxes)
        if found is not None:
            c, level = found
            try:
                g = near.settles_at(level, after=c, through=through)
            except CertificateNotProven:
                continue
            inside = int(np.sum(c.contains(V.points(), level)))
            if inside > count:
                best, count = (c, level, g), inside
    if best is None:
        return SettlingRegion(near, None, near.decrease.level, near.settles_at())
    outer, level, guarantee = best
    return SettlingRegion(near, outer, level, guarantee)


def _largest_level(system, V, kappa, controller, through, X, max_boxes):
    """The certificate of ``V`` with the largest level that was proven, or None."""
    P, v = V.points(), V.values.reshape(-1)
    # the corners of all simplices that are not inside `through`: below `small` V is inside it.
    # settles() encloses a level set only up to 1/1000 of the state box, so leave a little more
    room = np.maximum(V.step, 3e-3 * (np.asarray(X.hi, float) - X.lo))
    out = np.any((P < through.lo + room) | (P > through.hi - room), axis=1)
    small = float(np.min(v[out]))
    edge = 1e-9 * V.step
    border = np.any((P <= X.lo + edge) | (P >= X.hi - edge), axis=1)
    high = float(np.min(v[border])) if border.any() else float(np.max(v))
    c = 0.95 * (1 - kappa) * small  # runs come below 0.95 * small
    gain = np.zeros((system.n_u, system.n_x)) if controller is None else controller.K
    points = np.random.default_rng(0).uniform(X.lo, X.hi, (50_000, V.dim))
    high = min(high, _broken_level(system, V, gain, kappa, c, points))
    if not 0 < small < high:
        return None
    for share in _SHARES:
        level = share * high
        if level <= small:
            break
        c_ = _attempt(system, V, Decrease(kappa, c, level=level), controller, "boxes", max_boxes)
        if c_ is not None:
            return c_, level
    return None
