"""Search for quadratic certificates :math:`V(x) = x^\\top P x` of linear systems, also together
with a linear feedback (R-0308).

For :math:`x^+ = A x + B u + E w` the functions of this module propose a matrix :math:`P` and,
if asked, a gain :math:`K` with :math:`u = K x`. Then :func:`~ddma.core.check_certificate` proves
the inequality with the rule ``"matrix"`` (R-0307) on the rounded numbers. What they return is the
proven :class:`~ddma.core.Certificate`; when the proof fails they raise.

===============================  ================================================================
:func:`settling_certificate`     :math:`V^+ \\le \\kappa V`: runs without a disturbance settle at 0
:func:`smallest_ellipsoid`       a small ellipsoid that a disturbance can't push the state out of
:func:`largest_ellipsoid`        a large ellipsoid inside the state set that is never left, with
                                 inputs inside the input set
:func:`tracking_certificate`     two systems: the plant stays near a model (simulation function)
:func:`output_feedback`          an observer and a gain, for a sensor with an error
===============================  ================================================================

All but :func:`largest_ellipsoid` need no solver, only a Lyapunov or a Riccati equation (SciPy), so
they work with many states. :func:`largest_ellipsoid` solves matrix inequalities with CVXPY
(``pip install ddma[sdp]``).

Sources: `dogadin2024optimal`, Thm. 1 (the ellipsoid of a given closed loop), Thm. 4 (the best gain,
a Riccati equation) and Thm. 6 (output feedback); `dinh2026globally`, eqs. (3) and (4), the same
criterion; `fochesato2025synthesis`, (8) and Thm. 3.3, the matrix inequalities with state limits and
a set of first states. Input limits, disturbances in a box and the pair of systems are written out
in R-0308.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core import (
    AffineFeedback,
    Box,
    Certificate,
    CertificateNotProven,
    Decrease,
    Ellipsoid,
    Guarantee,
    LinearSystem,
    Quadratic,
    SystemPair,
    check_certificate,
)
from ..core.geometry._exact_matrices import Dyadic
from ..core.geometry.polytope import as_polytope

__all__ = [
    "EllipsoidCertificate",
    "OutputFeedback",
    "largest_ellipsoid",
    "output_feedback",
    "settling_certificate",
    "smallest_ellipsoid",
    "tracking_certificate",
]


@dataclass(frozen=True, eq=False)
class EllipsoidCertificate:
    """What a search returns: the proven ``certificate``, the matrix ``P``, the gain ``K`` (None
    without one), the factor ``alpha`` of the inequality :math:`V^+ \\le \\alpha V + 1 - \\alpha`
    (or :math:`V^+ \\le \\alpha V`), and the ``size`` that was made small or large.
    ``guarantee``: the statement about runs that was asked for (None: ask ``certificate``)."""

    certificate: Certificate
    P: np.ndarray
    K: np.ndarray | None
    alpha: float
    size: float
    guarantee: Guarantee | None = None

    @property
    def ellipsoid(self) -> Ellipsoid:
        """The set :math:`\\{x : x^\\top P x \\le 1\\}`."""
        return Ellipsoid(self.P)

    @property
    def level(self) -> float:
        """The level whose set is never left (1)."""
        return 1.0

    def contains(self, x):
        """Whether a state (or each row) lies in the set that is never left."""
        return self.certificate.contains(x, self.level)

    def safe_input(self, x):
        """:math:`u = K x` inside the set, None outside (one system, not a pair)."""
        x = np.asarray(x, float).reshape(-1)
        if not self.contains(x):
            return None
        return np.zeros(0) if self.K is None else self.K @ x

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "ellipsoid_certificate",
            "certificate": self.certificate.to_dict(),
            "P": self.P.tolist(),
            "K": None if self.K is None else self.K.tolist(),
            "alpha": float(self.alpha),
            "size": float(self.size),
        }


# --------------------------------------------------------------------------------- small helpers

#: Binary digits of the matrix :math:`P` that a search returns.
DIGITS = 48


def _short(X, bits: int = 26) -> np.ndarray:
    """``X`` with ``bits`` binary digits after those of its largest entry. Few digits make the exact
    check fast, and products of such matrices are floats again."""
    X = np.asarray(X, float)
    top = np.max(np.abs(X), initial=0.0)
    if top == 0:
        return X + 0.0
    unit = 2.0 ** (math.frexp(top)[1] - bits)
    return np.round(X / unit) * unit + 0.0


def _short_form(P, bits: int = 26) -> np.ndarray:
    """:func:`_short` for a quadratic form, in coordinates in which the diagonal is near 1, so that
    the units of the states do not matter."""
    d = 2.0 ** np.round(0.5 * np.log2(np.maximum(np.diag(P), 1e-300)))
    return _short(0.5 * (P + P.T) / d / d[:, None], bits) * d * d[:, None]


def _room(X) -> float:
    """How much larger than ``X`` the ellipsoid is made at first, as a share of ``X``.

    Rounding :math:`P = X^{-1}` to :data:`DIGITS` digits changes the inequality by about
    :math:`2^{-48}` times the condition number of ``X`` (states in units with diagonal 1). The room
    is :math:`2^{16}` times that, but at least 1e-7 and at most 1e-5. So the last digits of a
    processor do not decide whether the first try is proven, and the size that is returned changes
    with them only in its last digits too."""
    d = np.sqrt(np.diag(X))
    return float(np.clip(2.0 ** (16 - DIGITS) * np.linalg.cond(X / d / d[:, None]), 1e-7, 1e-5))


def _short_gain(K, bits: int = 24) -> np.ndarray:
    """:func:`_short` per column, one column per state."""
    return np.column_stack([_short(k, bits) for k in np.asarray(K, float).T])


def _lyapunov(F, Q) -> np.ndarray:
    """The solution of :math:`X = F X F^\\top + Q`. States in very different units make the equation
    badly scaled; no warning, because every result is proven afterwards."""
    from scipy.linalg import LinAlgWarning, solve_discrete_lyapunov

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LinAlgWarning)
        X = solve_discrete_lyapunov(F, Q)
    return 0.5 * (X + X.T)


def _radius(F) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(F)), initial=0.0))


def _linear(system) -> LinearSystem:
    if not isinstance(system, LinearSystem) or not system.is_discrete_time:
        raise TypeError("the search is for one LinearSystem in discrete time")
    if np.any(system.c):
        raise ValueError("the system has a constant c: move the origin to its resting point first")
    return system


def _outer(system) -> list:
    """The disturbance as blocks ``E_j p_j`` with :math:`\\|p_j\\|_2 \\le 1`: one per coordinate of
    a box, one for an ellipsoid. A set that is not symmetric is replaced by a symmetric box."""
    if not system.n_w:
        return []
    S = None if system.disturbance is None else system.disturbance.support
    if S is None:
        raise TypeError("the disturbance needs a set that contains it")
    if isinstance(S, Ellipsoid) and not np.any(S.center):
        return [system.E @ np.linalg.inv(np.linalg.cholesky(S.shape)).T]
    box = S if isinstance(S, Box) else S.box_hull()
    r = np.maximum(np.abs(box.lo), np.abs(box.hi))
    if not np.all(np.isfinite(r)):
        raise ValueError("the disturbance must be bounded")
    return [system.E[:, [i]] * r[i] for i in range(len(r)) if r[i] > 0]


def _shares(blocks: list, effect) -> np.ndarray:
    """Shares :math:`s_j` of the blocks, :math:`\\sum_j s_j = 1`, for the smallest size
    :math:`\\sum_j t_j / s_j`, where :math:`t_j` is the size that block j has alone:
    :math:`s_j \\propto \\sqrt{t_j}` [elementary: Cauchy-Schwarz]. ``effect`` is the matrix
    :math:`Q` with :math:`t_j = \\operatorname{tr}(E_j^\\top Q E_j)`."""
    size = np.sqrt([max(float(np.sum((effect @ b) * b)), 0.0) for b in blocks])
    size = np.maximum(size, 1e-6 * max(size.max(), 1e-300))
    return size / size.sum()


def _one_ball(blocks: list, shares) -> np.ndarray:
    """One matrix ``E`` with every sum of the blocks in :math:`\\{E p : \\|p\\|_2 \\le 1\\}`: block
    j divided by :math:`\\sqrt{s_j}` (Cauchy-Schwarz)."""
    return np.hstack([b / math.sqrt(s) for b, s in zip(blocks, shares)])


def _least(f: Callable, lo: float, hi: float, points: int = 40, rounds: int = 60) -> float:
    """The smallest found value of ``f`` on (lo, hi): a list of points, then a closer look."""
    xs = lo + (hi - lo) * (np.arange(1, points + 1) / (points + 1))
    values = [f(x) for x in xs]
    i = int(np.argmin(values))
    if not math.isfinite(values[i]):
        raise CertificateNotProven("no ellipsoid was found for any factor alpha")
    a, b = (xs[i - 1] if i else lo), (xs[i + 1] if i + 1 < points else hi)
    best = (values[i], xs[i])
    for _ in range(rounds):
        c, d = a + 0.381966 * (b - a), a + 0.618034 * (b - a)
        fc, fd = f(c), f(d)
        best = min(best, (fc, c), (fd, d))
        if fc <= fd:
            b = d
        else:
            a = c
        if b - a < 1e-7:
            break
    return float(best[1])


def _gain(controller, system) -> np.ndarray:
    if not system.n_u:
        return np.zeros((0, system.n_x))
    if controller is None:
        raise ValueError("the system has an input: give a controller, or design=True")
    if isinstance(controller, AffineFeedback):
        if np.any(controller.k0) or controller.L.shape[1]:
            raise ValueError("only u = K x is searched for")
        return controller.K
    return np.atleast_2d(np.asarray(controller, float))


def _limits(system) -> bool:
    """Whether the state or the input is limited."""
    sets = [system.state_space] + ([system.input_space] if system.n_u else [])
    parts = [as_polytope(S) for S in sets]
    return any(bool(np.any(np.isfinite(P.k))) or len(P.k_eq) > 0 for P in parts)


def _prove(system, P, K, decrease) -> Certificate:
    """The proof, without the solver: a search gives enough room for the formula."""
    controller = AffineFeedback(K) if system.n_u else None
    return check_certificate(
        system, Quadratic(P), decrease, controller, rule="matrix", tol=0.0, multipliers="formula"
    )


def _riccati(A, B, C, D, alpha: float) -> tuple:
    """:math:`(Q, K)` of `dogadin2024optimal`, Thm. 4, up to the factor :math:`1/(1 - \\alpha)`:
    the gain with the least :math:`\\sum_k \\alpha^{-k} |z_k|^2`."""
    from scipy.linalg import solve_discrete_are

    r = math.sqrt(alpha)
    Q = solve_discrete_are(A / r, B / r, C.T @ C, D.T @ D, s=C.T @ D)
    K = -np.linalg.solve(B.T @ Q @ B / alpha + D.T @ D, B.T @ Q @ A / alpha + D.T @ C)
    return Q, K


def _reach(F, E, alpha: float) -> np.ndarray:
    """:math:`X = F X F^\\top / \\alpha + E E^\\top / (1 - \\alpha)`, `dogadin2024optimal`, (2)."""
    X = _lyapunov(F / math.sqrt(alpha), E @ E.T / (1 - alpha))
    return 0.5 * (X + X.T)


def _weights(system, output) -> tuple:
    """The output :math:`z = C x + D u` whose size counts; default the state, and the inputs a
    little."""
    n, m = system.n_x, system.n_u
    if output is None:
        C = np.vstack([np.eye(n), np.zeros((m, n))])
        return C, np.vstack([np.zeros((n, m)), 1e-3 * np.eye(m)])
    C, D = output
    C = np.atleast_2d(np.asarray(C, float))
    D = np.zeros((len(C), m)) if D is None else np.asarray(D, float).reshape(len(C), m)
    return C, D


# --------------------------------------------------------------------------- without a disturbance


def settling_certificate(
    system: LinearSystem, kappa: float | None = None, controller=None, *, design: bool = False,
    output=None,
) -> EllipsoidCertificate:  # fmt: skip
    """:math:`P` with :math:`V^+ \\le \\kappa V` for a system without a disturbance, so that every
    run settles at 0.

    ``kappa``: the factor, above the square of the largest eigenvalue size of the closed loop;
    default halfway between that and 1. ``design=True``: a gain :math:`K` is searched for as well
    (then ``kappa`` defaults to 0.9), with little ``output`` :math:`z = C x + D u` (a pair
    ``(C, D)``). With a bounded state or input set the certificate holds on the largest level set
    that is found to respect them, and :math:`P` is scaled so that this level is 1."""
    s = _linear(system)
    if s.n_w:
        raise ValueError("the system has a disturbance: use smallest_ellipsoid")
    if design:
        alpha = 0.9 if kappa is None else float(kappa)
        _, K = _riccati(s.A, s.B, *_weights(s, output), alpha)
        K = _short_gain(K)
    else:
        K = _gain(controller, s)
    F = s.A + s.B @ K
    rho = _radius(F) ** 2
    if kappa is None and not design:
        alpha = _short(0.5 * (1 + rho), 20).item()
    elif not design:
        alpha = float(kappa)
    if not rho < alpha <= 1:
        raise CertificateNotProven(
            f"no quadratic function has V+ <= {alpha:g} V: the closed loop has a factor {rho:.6g}"
        )
    # the state is measured in units in which the closed loop is near balanced
    from scipy.linalg import matrix_balance

    _, (unit, _) = matrix_balance(F, permute=False, separate=True)
    P = _lyapunov((F / math.sqrt(alpha)).T, np.diag(unit**-2.0))
    P = 0.5 * (P + P.T) / np.linalg.eigvalsh(P)[-1]
    level = math.inf
    if _limits(s):
        X = np.linalg.inv(P)
        worst = 0.0
        limits = [(s.state_space, np.eye(s.n_x))] + ([(s.input_space, K)] if s.n_u else [])
        for S, G in limits:
            H, k = _open_rows(S)
            size = np.einsum("ij,jk,ik->i", H @ G, X, H @ G)
            worst = max(worst, float(np.max(size / k**2, initial=0.0)))
        if worst > 0:  # else no limit is ever reached
            P, level = P * worst * (1 + 1e-6), 1.0
    P = _short_form(P)
    c = _prove(s, P, K, Decrease(alpha, level=level))
    return EllipsoidCertificate(c, P, K if s.n_u else None, alpha, float(np.trace(P)))


def _open_rows(S) -> tuple:
    """The rows :math:`h x \\le k` of a set that has 0 inside."""
    P = as_polytope(S)
    keep = np.isfinite(P.k)
    if len(P.k_eq) or np.any(P.k[keep] <= 0):
        raise ValueError("0 must lie inside the state set and the input set")
    return P.H[keep], P.k[keep]


# ------------------------------------------------------------------------------ smallest ellipsoid


def smallest_ellipsoid(
    system: LinearSystem, controller=None, *, design: bool = False, output=None,
    alpha: float | None = None,
) -> EllipsoidCertificate:  # fmt: skip
    """A small ellipsoid :math:`\\{x^\\top P x \\le 1\\}` that is never left, whatever the
    disturbance does, and that runs from outside approach: :math:`V^+ \\le \\alpha V + 1 - \\alpha`.

    Small is measured by the output :math:`z = C x + D u` (``output=(C, D)``, default the state):
    the sum of the squared half axes of the set of :math:`z`, :math:`\\operatorname{tr}(C_K P^{-1}
    C_K^\\top)` with :math:`C_K = C + D K`. For a disturbance in a ball and each ``alpha`` this is
    the ellipsoid of `dogadin2024optimal`, Thm. 1, and with ``design=True`` the gain of Thm. 4,
    which is the best one for this ``alpha``. ``alpha``: default the best one found on (0, 1). For a
    disturbance in a box a ball around it is used in the search, so that a smaller ellipsoid may
    exist; the proof uses the box. Every axis is made a little longer, first between 1e-7 and
    1e-5 of its length, more only if that is not proven, so that the exact proof has room."""
    s = _linear(system)
    blocks = _outer(s)
    if not any(np.any(b) for b in blocks):
        raise ValueError("no disturbance: use settling_certificate")
    C, D = _weights(s, output)
    fixed = None if design else _gain(controller, s)
    if design and not s.n_u:
        raise ValueError("the system has no input to design")

    def gain(a):
        return _riccati(s.A, s.B, C, D, a)[1] if design else fixed

    def effect(a, K):
        """:math:`Q` of `dogadin2024optimal`, (3): the size of a disturbance alone is
        :math:`\\operatorname{tr}(E^\\top Q E)`."""
        Ck = C + D @ K
        return _lyapunov((s.A + s.B @ K).T / math.sqrt(a), Ck.T @ Ck / (1 - a))

    def size(a, K=None):
        try:
            K = gain(a) if K is None else K
            F = s.A + s.B @ K
            if not _radius(F) ** 2 < a:
                return math.inf
            t = [float(np.sum((effect(a, K) @ b) * b)) for b in blocks]
            return float(np.sum(np.sqrt(np.maximum(t, 0.0)))) ** 2
        except (np.linalg.LinAlgError, ValueError):
            return math.inf

    low = 0.0 if design else _radius(s.A + s.B @ fixed) ** 2
    if not low < 1:
        raise CertificateNotProven("the closed loop is not stable: no bounded set is approached")
    a = _least(size, low, 1.0) if alpha is None else float(alpha)
    a = _short(a, 24).item()  # then 1 - a is a float too
    K = gain(a)
    if design:
        K = _short_gain(K)
    if not math.isfinite(size(a, K)):
        raise CertificateNotProven(f"no ellipsoid for alpha = {a:g}")
    F = s.A + s.B @ K
    E = _one_ball(blocks, _shares(blocks, effect(a, K)))
    X = _reach(F, E, a)
    unit = np.sqrt(np.maximum(np.diag(X), 0.0))
    flat = unit < 1e-7 * unit.max()  # a state that no disturbance reaches gets a small width
    first = _room(X + 1e-6 * unit.max() ** 2 * np.diag(flat))
    for room in first * np.array([1, 10, 100, 1000]):
        more = math.sqrt(room * (1 - a)) * np.diag(np.where(flat, 0.0, unit))
        more = more + math.sqrt(1 - a) * 1e-3 * unit.max() * np.diag(flat)
        Y = _reach(F, np.hstack([E, more]), a) * (1 + room)
        P = _short_form(np.linalg.inv(Y), DIGITS)
        try:
            c = _prove(s, P, K, Decrease(a, 1.0 - a, level=1.0 if _limits(s) else math.inf))
        except CertificateNotProven as err:
            last = err
            continue
        Ck = C + D @ K
        value = float(np.trace(Ck @ np.linalg.inv(P) @ Ck.T))
        return EllipsoidCertificate(c, P, K if s.n_u else None, a, value)
    raise CertificateNotProven(f"the ellipsoid that was found is not proven: {last}")


# ------------------------------------------------------------------------------- largest ellipsoid


def largest_ellipsoid(
    system: LinearSystem, controller=None, *, design: bool = False, start=None,
    alpha: float | None = None, solver: str | None = None,
) -> EllipsoidCertificate:  # fmt: skip
    """The ellipsoid :math:`\\{x^\\top P x \\le 1\\}` of largest volume that is never left, lies in
    the state set, contains the box or ellipsoid ``start`` and, with ``design=True``, keeps
    :math:`u = K x` in the input set.

    For each ``alpha`` (default: a search on (0, 1)) one semidefinite program in :math:`X = P^{-1}`
    and :math:`Y = K X`: `fochesato2025synthesis`, (8), for a disturbance in a ball, extended to
    boxes and input limits in R-0308. The state set and the input set are polytopes with 0 inside,
    ``start`` is centred at 0. ``size`` is :math:`\\log\\det P^{-1}`. The inequality for all states,
    :math:`V^+ \\le \\alpha V + 1 - \\alpha`, is asked, and of each linear feedback only; so a
    larger set may be possible."""
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError("largest_ellipsoid needs CVXPY: pip install ddma[sdp]") from exc
    s = _linear(system)
    n, m = s.n_x, s.n_u
    if design and not m:
        raise ValueError("the system has no input to design")
    fixed = None if design else _gain(controller, s)
    H, k = _open_rows(s.state_space)
    G, h = _open_rows(s.input_space) if m else (np.zeros((0, 0)), np.zeros(0))
    # coordinates in which the state set has size 1
    hull = as_polytope(s.state_space).box_hull()
    width = np.minimum(np.abs(hull.lo), np.abs(hull.hi))
    if not np.all(np.isfinite(width)):
        raise ValueError("the state set must be bounded: else no ellipsoid is the largest")
    T, Ti = np.diag(width), np.diag(1 / width)
    A, B, blocks = Ti @ s.A @ T, Ti @ s.B, [Ti @ b for b in _outer(s)]
    E = np.hstack(blocks) if blocks else np.zeros((n, 0))
    inside = _start_points(start, n)

    def solve(a: float, room: float):
        X = cp.Variable((n, n), symmetric=True)
        if design:
            Y = cp.Variable((m, n))
            step = A @ X + B @ Y
        else:
            Y = (fixed @ T) @ X if m else None
            step = (A + B @ fixed @ T) @ X
        cons = []
        if blocks:
            mu = cp.Variable(len(blocks), nonneg=True)
            W = cp.diag(cp.hstack([mu[j] * np.ones(b.shape[1]) for j, b in enumerate(blocks)]))
            zero = np.zeros((n, E.shape[1]))
            M = cp.bmat([[a * X, zero, step.T], [zero.T, W, E.T], [step, E, X]])
            cons.append(cp.sum(mu) <= (1 - a) * (1 - room))
        else:
            M = cp.bmat([[a * X, step.T], [step, X]])
        cons.append(0.5 * (M + M.T) >> room * np.eye(M.shape[0]))
        for r, q in zip(H @ T, k):
            cons.append(r @ X @ r <= q**2 * (1 - room))
        for r, q in zip(G, h):
            v = cp.reshape(r @ Y, (1, n), order="C")
            block = cp.bmat([[np.array([[q**2 * (1 - room)]]), v], [v.T, X]])
            cons.append(0.5 * (block + block.T) >> 0)
        for kind, data in inside:
            if kind == "ball":
                cons.append(X >> Ti @ data @ Ti * (1 + room))
            else:
                v = (Ti @ data)[None] * math.sqrt(1 + room)
                block = cp.bmat([[np.eye(1), v], [v.T, X]])
                cons.append(0.5 * (block + block.T) >> 0)
        program = cp.Problem(cp.Maximize(cp.log_det(X)), cons)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # an inaccurate answer is checked anyway
                program.solve(solver=solver or "CLARABEL")
        except Exception:  # noqa: BLE001 - a solver that fails finds nothing
            return None
        if program.status not in ("optimal", "optimal_inaccurate") or X.value is None:
            return None
        K = np.linalg.solve(X.value, Y.value.T).T @ Ti if design else fixed
        return float(program.value) + 2 * float(np.sum(np.log(width))), T @ X.value @ T, K

    def value(a):
        out = solve(a, 1e-7)
        return math.inf if out is None else -out[0]

    a = _least(value, 0.0, 1.0, points=14, rounds=12) if alpha is None else float(alpha)
    a = _short(a, 24).item()
    last: Any = "the solver found nothing"
    for room in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        out = solve(a, room)
        if out is None:
            continue
        _, X, K = out
        K = _short_gain(K) if design else K
        P = _short_form(np.linalg.inv(0.5 * (X + X.T)), DIGITS)
        try:
            c = _prove(s, P, K, Decrease(a, 1.0 - a, level=1.0))
            if start is not None:
                c.safety(start=start)
        except CertificateNotProven as err:
            last = err
            continue
        size = -float(np.linalg.slogdet(P)[1])
        return EllipsoidCertificate(c, P, K if m else None, a, size)
    raise CertificateNotProven(f"no ellipsoid was proven for alpha = {a:g}: {last}")


def _start_points(start, n: int) -> list:
    """What must lie in the ellipsoid: corners of a box (one of each opposite pair), or the inverse
    shape of an ellipsoid."""
    if start is None:
        return []
    if isinstance(start, Ellipsoid) and not np.any(start.center):
        return [("ball", np.linalg.inv(start.shape))]
    if not isinstance(start, Box) or np.any(start.lo != -start.hi):
        raise ValueError("start must be a box or an ellipsoid with its centre at 0")
    r = start.hi
    if n > 10:  # too many corners: the ellipsoid through them
        return [("ball", np.diag(r**2 * n))]
    signs = 1 - 2 * ((np.arange(2 ** (n - 1))[:, None] >> np.arange(n)) & 1)
    return [("point", x * r) for x in signs]


# ----------------------------------------------------------------------------------- two systems


def tracking_certificate(
    concrete: LinearSystem, abstract: LinearSystem, T, controller=None, *, S=None, R=None,
    design: bool = False, output=None, alpha: float | None = None,
) -> EllipsoidCertificate:  # fmt: skip
    """A simulation function :math:`V(x, \\hat x) = (x - T \\hat x)^\\top P (x - T \\hat x)` of a
    plant and a model with fewer or as many states, with the input :math:`u = K (x - T \\hat x) + S
    \\hat x + R \\hat u` for the plant.

    The gap :math:`e = x - T \\hat x` is a linear system of its own if :math:`T \\hat A = A T + B S`
    (`girard2009hierarchical`, (8), and with a
    disturbance `kurtz2020robust`, Thm. 3, both in continuous time; here checked exactly, so ``T``
    and ``S`` need numbers with few digits; ``S`` defaults to 0): :math:`e^+ = (A + B K) e + (B R -
    T \\hat B) \\hat u + E w - T \\hat E \\hat w`. :func:`smallest_ellipsoid` for this system gives
    :math:`P` and, with ``design=True``, :math:`K`. ``R`` defaults to the best fit of :math:`B R = T
    \\hat B`. ``output``: the pair :math:`(C, D)` whose size :math:`C e + D K e` counts, default the
    output of the plant. The certificate is that of the pair, with level 1."""
    for s in (concrete, abstract):
        if not isinstance(s, LinearSystem) or not s.is_discrete_time:
            raise TypeError("both systems must be LinearSystem records in discrete time")
    a, b = concrete, abstract
    T = np.asarray(T, float).reshape(a.n_x, b.n_x)
    S = np.zeros((a.n_u, b.n_x)) if S is None else np.asarray(S, float).reshape(a.n_u, b.n_x)
    if R is None:
        R = _short(np.linalg.pinv(a.B) @ T @ b.B, 24)
    R = np.asarray(R, float).reshape(a.n_u, b.n_u)
    one = Dyadic.of
    left = one(T) @ one(b.A)
    right = one(a.A) @ one(T) + (one(a.B) @ one(S) if a.n_u else one(np.zeros(T.shape)))
    if np.any((left - right).ints != 0):
        raise ValueError(
            "T A_abstract = A T + B S must hold exactly; it misses by "
            f"{np.max(np.abs((left - right).floats())):.2e}"
        )
    offset = a.c - T @ b.c
    if np.any(offset):
        raise ValueError("the constants of the two systems do not match: c = T c_abstract")
    parts = []
    if b.n_u:
        box = b.input_space if isinstance(b.input_space, Box) else b.input_space.box_hull()
        r = np.maximum(np.abs(box.lo), np.abs(box.hi))
        parts.append((a.B @ R - T @ b.B) * r)
    parts += [*_outer(replace(a, c=None)), *(-T @ e for e in _outer(replace(b, c=None)))]
    E = np.hstack(parts) if parts else np.zeros((a.n_x, 0))
    E = E[:, np.any(E != 0, axis=0)]
    whole = lambda k: Box(np.full(k, -np.inf), np.full(k, np.inf))  # noqa: E731
    if not E.shape[1]:
        E = 1e-6 * np.eye(a.n_x)  # nothing pushes them apart: any small level does
    gap = LinearSystem(
        a.A, a.B if a.n_u else None, whole(a.n_x), whole(a.n_u), E=E,
        disturbance=Box(-np.ones(E.shape[1]), np.ones(E.shape[1])),
    )  # fmt: skip
    if output is None:
        output = (np.vstack([a.C, np.zeros((a.n_u, a.n_x))]),
                  np.vstack([np.zeros((len(a.C), a.n_u)), 1e-3 * np.eye(a.n_u)]))  # fmt: skip
    found = smallest_ellipsoid(gap, controller, design=design, output=output, alpha=alpha)
    K = np.zeros((a.n_u, a.n_x)) if found.K is None else found.K
    D = np.hstack([np.eye(a.n_x), -T])
    last: Any = None
    for bits, room in ((DIGITS, 0.0), (40, 1e-6), (30, 1e-4), (24, 1e-3), (18, 1e-2)):
        # fewer digits need more room: V a little smaller, the ellipsoid a little larger
        P = _short_form(found.P * (1 - room), bits)
        M, F = D.T @ P @ D, np.hstack([K, S - K @ T])
        exact_M = one(D).T @ one(P) @ one(D)
        exact_F = one(np.hstack([K, S])) + (-(one(K) @ one(T))).place(*F.shape, (0, a.n_x))
        if np.any((exact_M - one(M)).ints != 0) or np.any((exact_F - one(F)).ints != 0):
            last = "T has too many digits for exact products"
            continue
        try:
            c = check_certificate(
                SystemPair(a, b), Quadratic(M), Decrease(found.alpha, 1.0 - found.alpha, level=1.0),
                AffineFeedback(F, L=R) if a.n_u else None, rule="matrix", tol=0.0,
                multipliers="formula",
            )  # fmt: skip
        except CertificateNotProven as err:
            last = err
            continue
        return EllipsoidCertificate(c, P, K if a.n_u else None, found.alpha, found.size)
    raise CertificateNotProven(f"the function that was found is not proven: {last}")


# -------------------------------------------------------------------------------- output feedback


@dataclass(frozen=True, eq=False)
class OutputFeedback:
    """The controller :math:`\\hat x^+ = A \\hat x + B u + L (C_y \\hat x - y)`, :math:`u = K \\hat
    x`, the ``closed_loop`` with the state :math:`(x, \\hat x)` and output :math:`z`, and its
    smallest ellipsoid ``found`` with the proven certificate."""

    K: np.ndarray
    L: np.ndarray
    closed_loop: LinearSystem
    found: EllipsoidCertificate


def output_feedback(
    system: LinearSystem, C_y, D_y, output, *, alpha: float | None = None, K=None, L=None
) -> OutputFeedback:
    """The best gain :math:`K` and observer :math:`L` for a plant that is read through :math:`y =
    C_y x + D_y w`, so that the ellipsoid of the output :math:`z = C x + D u` is smallest
    (`dogadin2024optimal`, Thm. 6: two Riccati equations; it assumes :math:`E D_y^\\top = 0`,
    :math:`C^\\top D = 0` and a disturbance in the unit ball). ``K`` and ``L``, both or neither:
    given gains are evaluated instead. The result is a certificate of the closed loop with twice as
    many states. The plant has no limits on state and input."""
    from scipy.linalg import solve_discrete_are

    s = _linear(system)
    if _limits(s):
        raise ValueError("limits on the state or the input are not taken into account here")
    C, D = _weights(s, output)
    C_y, D_y = np.atleast_2d(np.asarray(C_y, float)), np.atleast_2d(np.asarray(D_y, float))
    ball = None if s.disturbance is None else s.disturbance.support
    if not isinstance(ball, Ellipsoid) or np.any(ball.center) or (K is None) != (L is None):
        raise ValueError("give a disturbance in an ellipsoid with centre 0, and both gains or none")
    root = np.linalg.inv(np.linalg.cholesky(ball.shape)).T
    E, V = s.E @ root, D_y @ root
    if K is None and (np.abs(E @ V.T).max() > 1e-12 or np.abs(C.T @ D).max() > 1e-12):
        raise ValueError("the theorem needs E D_y' = 0 and C' D = 0")

    def gains(a):
        _, K = _riccati(s.A, s.B, C, D, a)
        r = math.sqrt(a)
        X = solve_discrete_are(s.A.T / r, C_y.T / r, E @ E.T, V @ V.T)
        L = -np.linalg.solve(C_y @ X @ C_y.T / a + V @ V.T, C_y @ X @ s.A.T / a).T
        return K, L

    def loop(K, L):
        A = np.block([[s.A, s.B @ K], [-L @ C_y, s.A + s.B @ K + L @ C_y]])
        n = 2 * s.n_x
        whole = Box(np.full(n, -np.inf), np.full(n, np.inf))
        return LinearSystem(A, None, whole, Box(np.zeros(0), np.zeros(0)),
                            E=np.vstack([s.E, -L @ D_y]), C=np.hstack([C, D @ K]),
                            disturbance=ball)  # fmt: skip

    def size(a):
        try:
            c = loop(*gains(a))
            if not _radius(c.A) ** 2 < a:
                return math.inf
            return float(np.trace(c.C @ _reach(c.A, c.E @ root, a) @ c.C.T))
        except (np.linalg.LinAlgError, ValueError):
            return math.inf

    if K is None:
        alpha = _least(size, 0.0, 1.0) if alpha is None else float(alpha)
        K, L = _short_gain(gains(alpha)[0]), _short(gains(alpha)[1], 24)
    K, L = np.atleast_2d(np.asarray(K, float)), np.atleast_2d(np.asarray(L, float))
    closed = loop(K, L)
    found = smallest_ellipsoid(closed, output=(closed.C, None), alpha=alpha)
    return OutputFeedback(K, L, closed, found)
