"""Control of a large linear system through a small one, with an error measured against the energy
of the signals: the :math:`(\\gamma, \\delta, \\rho)`-abstraction of Pirastehzad, van der Schaft and
Besselink 2026 (`pirastehzad2026hierarchical`; theory page ``R-0164``).

The concrete system and the abstraction are linear, in continuous time,

.. math::

   \\dot x_i = A_i x_i + B_i u_i + E_i w_i + F_i d_i,\\quad y_i = C_i x_i,\\qquad i = c, a,

with an external signal :math:`w_i` that both have, and a disturbance :math:`d_c`. A controller is
designed on the small system, :math:`u_a = L x_a + v_a` with :math:`L^\\top L \\preceq \\rho I`. The
*interface* :math:`(u_c, d_a) = K (x_c, x_a) + G w_a` carries it over: for all these :math:`L` at
once the joint system is stable and, in energies (integrals of squares),

.. math::

   \\|y_c - y_a\\|^2 \\le \\gamma \\|w_c - w_a\\|^2 + \\delta (\\|w_c\\|^2 + \\|w_a\\|^2)
   + \\mu \\|d_c\\|^2 + \\zeta \\|v_a\\|^2 + V(x(0)).

:func:`energy_abstraction` finds a small system with its interface, :func:`energy_interface` the
interface for a small system that is given, and :func:`check_energy_abstraction` checks any
candidate in exact arithmetic.

**What the definition leaves open.** Two useless answers satisfy it for every
:math:`\\gamma, \\delta, \\rho` in many cases (R-0164, items 6 and 7):

- an abstraction whose output is always 0, with an interface that keeps the output of the concrete
  system near 0;
- for a stable concrete system, an interface that does nothing (:math:`u_c = 0`) and drives the
  abstraction by :math:`d_a` so that it copies the concrete system. A controller designed on such an
  abstraction has no effect on the concrete system.

ddma always excludes the first: the output of the abstraction is that of the concrete system at the
matching state, :math:`C_a = C_c \\Pi`, and the abstraction may not be damped faster than a given
``rate``. It excludes the second by default: the abstraction has no :math:`d_a`, so it runs exactly
as designed and the concrete system does the following. With ``driven=True`` it has one, as in the
source, and then the search can end in the second answer.

The bound is about the linear equations with all states allowed; a bounded state set of the concrete
system is not part of the claim.

**How.** For a fixed ``basis`` :math:`\\Pi` (:math:`x_c \\approx \\Pi x_a`) the inequality of the
source's Thm. 1 is linear in all other unknowns, the matrices of the abstraction included, when it
is written for the error :math:`x_c - \\Pi x_a` [elementary]. Among the solutions ddma takes the one
with the smallest interface. The basis comes from Thm. 2, whose rank condition is replaced by a
small trace: a heuristic, so "nothing found" does not mean that no abstraction exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.relation.energy import EnergyBound
from ..numerics.certificates import CertificateError
from .energy_similarity import _fractions, _positive_definite

__all__ = [
    "EnergyAbstraction",
    "EnergyInterface",
    "check_energy_abstraction",
    "energy_abstraction",
    "energy_interface",
]

_KEY = "pirastehzad2026hierarchical"


@dataclass(frozen=True, eq=False)
class EnergyInterface:
    """The interface :math:`(u_c, d_a) = K (x_c, x_a) + G w_a` of the source, eq. (4).

    - ``K``: one row per entry of :math:`(u_c, d_a)`, one column per state of
      :math:`(x_c, x_a)`;
    - ``G``: as many rows, one column per external signal;
    - ``n_inputs``: how many of the rows are :math:`u_c`; the others are :math:`d_a`."""

    K: np.ndarray
    G: np.ndarray
    n_inputs: int
    name: str = field(default="energy_interface", init=False)

    def __post_init__(self):
        K, G = (np.array(M, dtype=float) for M in (self.K, self.G))
        if K.ndim != 2 or G.ndim != 2 or len(K) != len(G):
            raise ValueError("K and G must be matrices with as many rows")
        if not (np.all(np.isfinite(K)) and np.all(np.isfinite(G))):
            raise ValueError("K and G must be finite")
        if not 1 <= self.n_inputs <= len(K):
            raise ValueError("n_inputs counts the first rows of K: from 1 to all of them")
        for name, M in (("K", K), ("G", G)):
            M.setflags(write=False)
            object.__setattr__(self, name, M)

    def signals(self, x_c, x_a, w_a) -> tuple:
        """:math:`(u_c, d_a)` at the states ``x_c``, ``x_a`` and the abstract external signal."""
        x = np.concatenate([np.ravel(np.asarray(v, float)) for v in (x_c, x_a)])
        v = self.K @ x + self.G @ np.ravel(np.asarray(w_a, float))
        return v[: self.n_inputs], v[self.n_inputs :]

    def concrete_inputs(self, x_c, x_a, u_a):
        """Raises: this interface reads the external signal, not the abstract input."""
        raise ValueError("this interface needs w_a and also gives d_a: use signals(x_c, x_a, w_a)")

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "interface",
            "name": self.name,
            "K": self.K.tolist(),
            "G": self.G.tolist(),
            "n_inputs": self.n_inputs,
        }


# --------------------------------------------------------------------------------- the check


def _record(bound, interface):
    from ..core import EnergyDistance, Precision, Relation

    return Relation(
        "energy_abstraction", "abstract", EnergyDistance(), Precision(bound), interface=interface
    )


def _parts(system, external: int):
    """A, B, C and the two parts of E: external signals, disturbance."""
    E = np.asarray(system.E, float)
    A, B, C = (np.asarray(M, float) for M in (system.A, system.B, system.C))
    return A, B, C, E[:, :external], E[:, external:]


def _with_outputs(system):
    """The system with the whole space as output space, where it names none."""
    from dataclasses import replace

    from ..core import Box, LinearSystem

    if not isinstance(system, LinearSystem) or system.output_space is not None:
        return system
    p = len(system.C)
    return replace(system, output_space=Box([-np.inf] * p, [np.inf] * p))


def _joint(concrete, abstract, bound: EnergyBound, interface: EnergyInterface):
    """The matrices of the source's eq. (7) for x = (x_c, x_a), after the systems, the bound and
    the shapes were checked (:class:`~ddma.core.RelationError`, ValueError)."""
    from ..core.relation.energy import _check_abstraction

    _check_abstraction(concrete, abstract, _record(bound, interface))
    k = bound.external
    Ac, Bc, Cc, Ec, Fc = _parts(concrete, k)
    Aa, Ba, Ca, Ea, Fa = _parts(abstract, k)
    nc, na, mc, ma, qc, qa = (len(Ac), len(Aa), Bc.shape[1], Ba.shape[1], Fc.shape[1], Fa.shape[1])
    if bound.virtual_weight is None or (qc and bound.disturbance_weight is None):
        raise ValueError("the bound needs virtual_weight, and disturbance_weight when there is d_c")
    if (
        interface.n_inputs != mc
        or interface.K.shape != (mc + qa, nc + na)
        or interface.G.shape != (mc + qa, k)
    ):
        raise ValueError(
            f"the interface must have {mc + qa} rows ({mc} for u_c), {nc + na} columns in K and "
            f"{k} in G"
        )

    def z(a, b):
        return np.zeros((a, b))

    return {
        "A": np.block([[Ac, z(nc, na)], [z(na, nc), Aa]]),
        "B": np.block([[Bc, z(nc, qa)], [z(na, mc), Fa]]),
        "C": np.hstack([Cc, -Ca]),
        "E": np.block([[Ec, z(nc, k)], [z(na, k), Ea]]),
        "F": np.block([[Fc, z(nc, ma)], [z(na, qc), Ba]]),
        "M": np.vstack([z(nc, ma), Ba]),
        "N": np.hstack([z(na, nc), np.eye(na)]),
        "sizes": (nc, na, k, qc, ma),
    }  # fmt: skip


def _inequality(joint, bound: EnergyBound, K, G, P, multiplier):
    """Minus the matrix of :func:`check_energy_abstraction`, with the arithmetic of the entries of
    its arguments (floats, or fractions in arrays of objects). ``multiplier`` None leaves out the
    two terms of the abstract feedback."""
    A, B, C, E, F, M, N = (joint[key] for key in "ABCEFMN")
    _, _, k, qc, ma = joint["sizes"]
    n = len(A)
    number = type(P.flat[0])
    g, d = number(bound.gap_weight), number(bound.input_weight)
    X = P @ (A + B @ K)
    X = X + X.T + C.T @ C
    if multiplier is not None:
        a, PM = number(multiplier), P @ M
        X = X + a * (PM @ PM.T) + (number(bound.feedback_bound) / a) * (N.T @ N)
    EG = E + np.hstack([np.zeros((n, k), dtype=int), B @ G])
    S = np.zeros((n + 2 * k + qc + ma,) * 2, dtype=P.dtype)
    S[:n, :n] = -X
    W = -(P @ np.hstack([EG, F]))
    S[:n, n:], S[n:, :n] = W, W.T
    I = np.eye(k, dtype=int)  # noqa: E741
    S[n : n + 2 * k, n : n + 2 * k] = np.block([[(g + d) * I, -g * I], [-g * I, (g + d) * I]])
    j = n + 2 * k
    if qc:
        S[j : j + qc, j : j + qc] = number(bound.disturbance_weight) * np.eye(qc, dtype=int)
    S[j + qc :, j + qc :] = number(bound.virtual_weight) * np.eye(ma, dtype=int)
    return S


def _exact(joint, bound, K, G, multiplier) -> bool:
    """The check in exact arithmetic for the matrices of the joint system."""
    exact = {key: v if key == "sizes" else _fractions(v) for key, v in joint.items()}
    P = _fractions(bound.storage)
    return _positive_definite(P) and _positive_definite(
        _inequality(exact, bound, _fractions(K), _fractions(G), P, multiplier)
    )


def _find_multiplier(joint, bound, K, G):
    """``(multiplier, margin)``: the multiplier with the largest smallest eigenvalue of the
    inequality, scaled to a diagonal of ones (a concave problem in one variable), or None."""
    from scipy.optimize import minimize_scalar

    P = bound.storage
    S = _inequality(joint, bound, K, G, P, None)
    if not (np.all(np.isfinite(S)) and np.all(np.diag(S) > 0)):
        return None
    s = 1 / np.sqrt(np.diag(S))
    S = S * np.outer(s, s)
    n = len(P)
    U, V = np.zeros_like(S), np.zeros_like(S)
    PM, N = s[:n, None] * (P @ joint["M"]), joint["N"] * s[:n]
    U[:n, :n], V[:n, :n] = PM @ PM.T, bound.feedback_bound * (N.T @ N)
    u, v = np.linalg.norm(U, 2), np.linalg.norm(V, 2)
    middle = np.sqrt(v / u) if u > 0 else 1.0

    def low(e):
        a = middle * np.exp(e)
        return -np.linalg.eigvalsh(S - a * U - V / a)[0]

    best = minimize_scalar(low, bounds=(-25, 25), method="bounded", options={"xatol": 1e-4})
    return float(middle * np.exp(best.x)), float(-best.fun)


def check_energy_abstraction(
    concrete, abstract, bound: EnergyBound, interface: EnergyInterface, multiplier=None
) -> bool:
    """Whether an interface, a storage :math:`P` and the weights in ``bound`` satisfy the inequality
    of the source for every :math:`L^\\top L \\preceq \\rho I`: eq. (16) with the terms of eq. (20),
    before :math:`\\mu` and :math:`\\zeta` are eliminated,

    .. math::

       \\begin{pmatrix} A_K^\\top P + P A_K + C^\\top C + \\alpha P M M^\\top P
       + \\tfrac{\\rho}{\\alpha} N^\\top N & P (E + B G D) & P F \\\\
       \\cdot & -Q(\\gamma, \\delta) & 0 \\\\ \\cdot & \\cdot & -R(\\mu, \\zeta)
       \\end{pmatrix} \\prec 0, \\qquad P \\succ 0,

    with :math:`A_K = A + B K` and the joint matrices of eq. (7). ``multiplier`` is
    :math:`\\alpha > 0`; None searches one.

    Decided in exact arithmetic on the numbers as stored: True is a proof for them, also of the
    stability of the joint system. ``bound`` must have a storage, ``feedback_bound``, ``external``,
    ``virtual_weight`` and, when the concrete system has a disturbance, ``disturbance_weight``."""
    joint = _joint(_with_outputs(concrete), _with_outputs(abstract), bound, interface)
    if multiplier is None:
        found = _find_multiplier(joint, bound, interface.K, interface.G)
        if found is None:
            return False
        multiplier = found[0]
    if not (np.isfinite(multiplier) and multiplier > 0):
        raise ValueError("multiplier must be finite and > 0")
    return _exact(joint, bound, interface.K, interface.G, multiplier)


# --------------------------------------------------------------------------------- the result


@dataclass(frozen=True, eq=False)
class EnergyAbstraction:
    """A checked :math:`(\\gamma, \\delta, \\rho)`-abstraction (:func:`energy_abstraction`,
    :func:`energy_interface`).

    - ``concrete``, ``abstract``: the systems; the first ``bound.external`` columns of ``E`` are
      the external signal, the others the disturbance;
    - ``bound``: the weights and the storage (:class:`~ddma.core.EnergyBound`);
    - ``interface``: :class:`EnergyInterface`;
    - ``multiplier``: :math:`\\alpha` of :func:`check_energy_abstraction`;
    - ``margin``: the smallest eigenvalue of the checked matrix, scaled to a diagonal of ones, in
      double precision (the check itself is exact);
    - ``info``: ``input_gain``, a number :math:`t` with :math:`|u_c - G_1 w_a|^2 \\le t\\,V(x)`
      (:math:`G_1` the rows of ``G`` for :math:`u_c`), and ``basis`` :math:`\\Pi` when ddma built
      the abstraction."""

    concrete: object
    abstract: object
    bound: EnergyBound
    interface: EnergyInterface
    multiplier: float
    margin: float
    info: dict = field(default_factory=dict)

    def simulate(self, times, L, v_a=None, w_c=None, w_a=None, d_c=None, x0=None) -> dict:
        """Both systems under the abstract controller :math:`u_a = L x_a + v_a` and the interface,
        for signals sampled at evenly spaced ``times`` (one row per instant) and held until the
        next; exact at the instants for such signals. ``x0``: the first states
        :math:`(x_c, x_a)` as a pair (default zero).

        Returns the outputs ``y_c``, ``y_a``, the states ``x``, the signals ``u_a``, ``u_c``,
        ``d_a``, and ``energies`` with ``gap`` (estimated by the trapezoidal rule), ``total``,
        the right-hand side of the bound, and ``peak``, its bound on the gap at every instant.
        Raises ValueError when :math:`L^\\top L \\preceq \\rho I` fails."""
        from ..core.system.exponential import matrix_exponential

        j = _joint(self.concrete, self.abstract, self.bound, self.interface)
        nc, na, k, qc, ma = j["sizes"]
        K, G, b = self.interface.K, self.interface.G, self.bound
        L = np.asarray(L, float).reshape(ma, na)
        if np.linalg.norm(L, 2) ** 2 > b.feedback_bound * (1 + 1e-12):
            raise ValueError("the feedback is larger than feedback_bound allows")
        t = np.asarray(times, float)
        h, near = np.diff(t), 8 * np.finfo(float).eps * float(np.abs(t).max(initial=0.0))
        if (
            t.ndim != 1
            or len(t) < 2
            or not (np.all(h > 0) and np.allclose(h, h[0], rtol=1e-6, atol=near))
        ):
            raise ValueError("times must be evenly spaced and increasing")

        def signal(v, m, name):
            v = np.zeros((len(t), m)) if v is None else np.asarray(v, float)
            v = v[:, None] if v.ndim == 1 else v
            if v.shape != (len(t), m):
                raise ValueError(f"{name} needs one row per instant and {m} columns")
            return v

        wc, wa = signal(w_c, k, "w_c"), signal(w_a, k, "w_a")
        dc, va = signal(d_c, qc, "d_c"), signal(v_a, ma, "v_a")
        A = j["A"] + j["B"] @ K + j["M"] @ L @ j["N"]
        E = j["E"].copy()
        E[:, k:] += j["B"] @ G
        top = np.hstack([A, E, j["F"]])
        n, W = nc + na, np.hstack([wc, wa, dc, va])
        step = matrix_exponential(np.vstack([top, np.zeros((W.shape[1], top.shape[1]))]) * h[0])[:n]
        X = np.zeros((len(t), n))
        if x0 is not None:
            first = [np.ravel(np.asarray(v, float)) for v in x0]
            if [len(v) for v in first] != [nc, na]:
                raise ValueError(f"x0 must be a pair of states with {nc} and {na} entries")
            X[0] = np.concatenate(first)
        for i in range(len(t) - 1):
            X[i + 1] = step @ np.r_[X[i], W[i]]
        yc, ya = X[:, :nc] @ self.concrete.C.T, X[:, nc:] @ self.abstract.C.T
        answer = X @ K.T + wa @ G.T

        def held(v):
            return float(np.sum(v[:-1] ** 2) * h[0])

        parts = dict(input_gap=held(wc - wa), inputs=held(wc) + held(wa), disturbance=held(dc),
                     virtual=held(va), start=b.start_cost(X[0, :nc], X[0, nc:]))  # fmt: skip
        g = np.sum((yc - ya) ** 2, axis=1)
        return {
            "x": X,
            "y_c": yc,
            "y_a": ya,
            "u_a": X[:, nc:] @ L.T + va,
            "u_c": answer[:, : self.interface.n_inputs],
            "d_a": answer[:, self.interface.n_inputs :],
            "energies": {
                "gap": float(np.sum(g[1:] + g[:-1]) * h[0] / 2),
                "total": b.total(**parts),
                "peak": b.peak(self.concrete.C, self.abstract.C, **parts),
            },
        }

    def as_abstraction(self):
        """The record: relation ``energy_abstraction`` with its guarantee (R-0164). Checks the
        inequality again."""
        from ..core import Abstraction, Citation, Guarantee, Method, RelationHolds

        if not check_energy_abstraction(
            self.concrete, self.abstract, self.bound, self.interface, self.multiplier
        ):
            raise CertificateError("energy_abstraction: the numbers fail the check")
        r = _record(self.bound, self.interface)
        g = Guarantee(
            RelationHolds(r), sources=(Citation(_KEY, "Def. 1, Thm. 1"),), results=("R-0164",)
        )
        method = Method(
            "ddma.methods.energy_abstraction",
            sources=(Citation(_KEY, "Thms. 1 and 2"),),
            parameters={"margin": self.margin, "multiplier": self.multiplier},
        )
        return Abstraction(self.concrete, self.abstract, r, (g,), method)


# --------------------------------------------------------------------------------- the search


def _balance(A, G, C) -> np.ndarray:
    """Sizes of the states for which the rows and columns of (A, G; C, 0) that belong to a state
    have about the same norm (Osborne's iteration), so that the units of the states do not
    matter. Powers of 2."""
    off = np.abs(A - np.diag(np.diag(A)))
    size = np.ones(len(A))
    for _ in range(100):
        old = size.copy()
        for i in range(len(A)):
            row = np.sqrt(np.sum((off[i] * size) ** 2) + np.sum(G[i] ** 2)) / size[i]
            column = np.sqrt(np.sum((off[:, i] / size) ** 2) + np.sum(C[:, i] ** 2)) * size[i]
            if row > 0 and column > 0:
                size[i] *= np.sqrt(row / column)
        if np.allclose(np.log(size), np.log(old), atol=0.01):
            break
    return 2.0 ** np.round(np.log2(size))


def _mix(bound: EnergyBound, k: int) -> np.ndarray:
    """T with T^T Q(gamma, delta) T = I: (w_c, w_a) from their mean and difference, each in units
    of its weight."""
    g, d = bound.gap_weight, bound.input_weight
    T = np.array([[1, 1], [1, -1]]) / np.sqrt(2) @ np.diag([1 / np.sqrt(d), 1 / np.sqrt(2 * g + d)])
    return np.kron(T, np.eye(k))


def _solve(problem) -> bool:
    """Clarabel, or SCS where Clarabel is missing (as a second try SCS is slow and rarely helps)."""
    import cvxpy as cp

    solver = next(s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers())
    try:
        problem.solve(solver=solver)
    except cp.error.SolverError:
        return False
    return problem.status in ("optimal", "optimal_inaccurate")


def _program(state, external, disturbance, output, feedback, multiplier, gains, storage, extra,
             strict):  # fmt: skip
    """The inequality of Thm. 1 after the Schur complements, as constraints with the smallest gain
    of the interface as the objective. All blocks are CVXPY expressions in scaled units; the
    weights of all signals are 1. ``gains`` maps the scaled state to the interface."""
    import cvxpy as cp

    side = [external, disturbance, output, feedback]
    widths = [M.shape[1] for M in side]
    lower = [
        [-(multiplier if i == 3 else 1.0) * np.eye(a) if i == j else np.zeros((a, b))
         for j, b in enumerate(widths)]
        for i, a in enumerate(widths)
    ]  # fmt: skip
    keep = [i for i, a in enumerate(widths) if a]
    rows = [[state] + [side[i] for i in keep]]
    rows += [[side[i].T] + [lower[i][j] for j in keep] for i in keep]
    big = cp.bmat(rows)
    size = big.shape[0]
    t = cp.Variable()
    limit = cp.bmat([[storage, gains.T], [gains, t * np.eye(gains.shape[0])]])
    return cp.Problem(
        cp.Minimize(t),
        [
            (big + big.T) / 2 << -strict * np.eye(size),
            (limit + limit.T) / 2 >> 0,
            (storage + storage.T) / 2 >> strict * np.eye(storage.shape[0]),
            multiplier >= strict,
            *extra,
        ],
    )


def _need_sdp():
    from ..numerics.certificates import sdp_available

    if not sdp_available():
        raise ImportError("this needs CVXPY with a semidefinite solver: pip install 'ddma[sdp]'")


def _finish(concrete, abstract, bound, K, G, storage, info, free_disturbance):
    """The result for candidate numbers, or None when they fail the exact check."""
    from dataclasses import replace

    try:
        bound = replace(bound, storage=(storage + storage.T) / 2)
        if free_disturbance:  # any number until the smallest one is known
            bound = replace(bound, disturbance_weight=1.0)
    except ValueError:  # not positive definite for the core's check
        return None
    interface = EnergyInterface(K, G, concrete.n_u)
    joint = _joint(concrete, abstract, bound, interface)
    if free_disturbance:
        mu = _smallest_disturbance_weight(joint, bound, K, G)
        if mu is None:
            return None
        bound = replace(bound, disturbance_weight=mu)
    found = _find_multiplier(joint, bound, K, G)
    if found is None or not found[1] > -1e-12:  # close calls are left to the exact check
        return None
    if not _exact(joint, bound, K, G, found[0]):
        return None
    K1 = K[: concrete.n_u]
    gain = np.linalg.eigvalsh(K1 @ np.linalg.solve(bound.storage, K1.T))[-1]
    info = {**info, "input_gain": float(max(gain, 0.0))}
    return EnergyAbstraction(concrete, abstract, bound, interface, *found, info)


def _smallest_disturbance_weight(joint, bound, K, G, slack=0.05):
    """The smallest weight of d_c for this interface and storage, with some slack, or None."""
    from scipy.optimize import minimize_scalar

    nc, na, k, qc, ma = joint["sizes"]
    without = {**joint, "F": joint["F"] * np.r_[np.zeros(qc), np.ones(ma)]}
    found = _find_multiplier(without, bound, K, G)
    if found is None or not found[1] > 0:
        return None
    first = nc + na + 2 * k
    dc = np.arange(first, first + qc)
    others = np.r_[0:first, first + qc : first + qc + ma]

    def weight(e):
        S = _inequality(joint, bound, K, G, bound.storage, found[0] * np.exp(e))
        R = S[np.ix_(others, others)]
        if not np.all(np.diag(R) > 0):
            return np.inf
        s = 1 / np.sqrt(np.diag(R))
        R = R * np.outer(s, s)
        if not np.linalg.eigvalsh(R)[0] > 0:
            return np.inf
        W = S[np.ix_(others, dc)] * s[:, None]
        return float(np.linalg.eigvalsh(W.T @ np.linalg.solve(R, W))[-1])

    grid = np.linspace(-6, 6, 49)
    values = [weight(e) for e in grid]
    i = int(np.argmin(values))
    if not np.isfinite(values[i]):
        return None
    best = minimize_scalar(weight, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 48)]),
                           method="bounded")  # fmt: skip
    mu = min(best.fun, values[i])
    return float(mu * (1 + slack)) if mu > 0 else float(np.finfo(float).tiny ** 0.25)


def _bound(gap_weight, input_weight, feedback_bound, external, virtual_weight, disturbance_weight):
    return EnergyBound(
        gap_weight,
        input_weight,
        disturbance_weight,
        virtual_weight=virtual_weight,
        feedback_bound=feedback_bound,
        external=external,
    )


# Margins of the inequality to try, in scaled units. The best interface lies on the edge of the
# inequality, so the solver's numbers can miss the exact check by its tolerance: then a larger
# margin helps. A smaller one helps where the inequality has little room.
_STRICT = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e-7, 1e-9)


def energy_interface(
    concrete,
    abstract,
    *,
    gap_weight: float,
    input_weight: float,
    feedback_bound: float,
    virtual_weight: float,
    disturbance_weight: float | None = None,
    external: int = 1,
) -> EnergyAbstraction:
    """The interface between two given systems, by the source's Thm. 1.

    The weights are :math:`\\gamma`, :math:`\\delta`, :math:`\\rho`, :math:`\\zeta` and
    :math:`\\mu`; the source fixes only the first three and asks that some :math:`\\zeta, \\mu`
    exist. ``disturbance_weight`` None does the same for :math:`\\mu`: it is not used in the
    search and stated afterwards, and can be large. The first ``external`` columns of ``E`` of both
    systems are the external signal, the others the disturbance.

    Among all interfaces the one with the smallest :math:`t` is taken for which
    :math:`|K x|^2 \\le t V(x)`, after an overall scaling of :math:`u_c` and :math:`d_a`
    [elementary]. The channels of :math:`u_c` count alike in the units of the system.

    The interface may work mostly by :math:`d_a`, if the abstraction has one: look at the rows of
    ``interface.K`` that belong to :math:`u_c`.

    Raises :class:`~ddma.numerics.certificates.CertificateError` when nothing passes the check,
    which is no proof that there is no such relation."""
    import cvxpy as cp

    _need_sdp()
    concrete, abstract = _with_outputs(concrete), _with_outputs(abstract)
    bound = _bound(gap_weight, input_weight, feedback_bound, external, virtual_weight,
                   disturbance_weight)  # fmt: skip
    _refuse(concrete, abstract, bound)
    k = bound.external
    Ac, Bc, Cc, Ec, Fc = _parts(concrete, k)
    Aa, Ba, Ca, Ea, Fa = _parts(abstract, k)
    nc, na, mc, qa = len(Ac), len(Aa), Bc.shape[1], Fa.shape[1]
    A = np.block([[Ac, np.zeros((nc, na))], [np.zeros((na, nc)), Aa]])
    T = _mix(bound, k)
    vb = Ba / np.sqrt(bound.virtual_weight)
    Fd = Fc / np.sqrt(bound.disturbance_weight or 1.0)
    drive = np.block([[Ec, np.zeros_like(Ec), Fd, np.zeros((nc, vb.shape[1]))],
                      [np.zeros_like(Ea), Ea, np.zeros((na, Fd.shape[1])), vb]])  # fmt: skip
    drive[:, : 2 * k] = drive[:, : 2 * k] @ T
    C = np.hstack([Cc, -Ca])
    size = _balance(A, drive, C)
    rate = _norm(A * np.outer(1 / size, size))  # the unit of time
    size = _balance(A / rate, drive / rate, C)
    A, drive, C = A * np.outer(1 / size, size) / rate, drive / size[:, None] / rate, C * size
    B = np.block([[Bc, np.zeros((nc, qa))], [np.zeros((na, mc)), Fa]]) / size[:, None] / rate
    unit = 1 / np.array([_norm(B[:, :mc])] * mc + [_norm(B[:, mc:])] * qa)
    B = B * unit
    M = np.vstack([np.zeros((nc, Ba.shape[1])), Ba]) / size[:, None] / rate
    N = np.hstack([np.zeros((na, nc)), np.sqrt(bound.feedback_bound) * np.diag(size[nc:])])
    ratio = np.sqrt(_norm(N) / _norm(M))
    M, N = M * ratio, N / ratio
    for strict in _STRICT:
        Y = cp.Variable((nc + na,) * 2, symmetric=True)
        Z, G, a = cp.Variable((mc + qa, nc + na)), cp.Variable((mc + qa, k)), cp.Variable()
        X = A @ Y + B @ Z
        W = drive[:, : 2 * k] + (B @ G) @ (T[k:] * np.sqrt(bound.input_weight))
        Fs = drive[:, 2 * k :] if disturbance_weight else drive[:, 2 * k + Fd.shape[1] :]
        problem = _program(X + X.T + a * (M @ M.T), W, Fs, Y @ C.T, Y @ N.T, a, Z, Y, [], strict)
        if not _solve(problem):
            continue
        P = np.linalg.inv(Y.value)
        K = (unit[:, None] * (Z.value @ P)) / size
        P = P / np.outer(size, size) / rate
        found = _finish(concrete, abstract, bound, K,
                        unit[:, None] * G.value * np.sqrt(bound.input_weight), P, {},
                        bool(Fc.shape[1]) and disturbance_weight is None)  # fmt: skip
        if found is not None:
            return found
    raise CertificateError(
        "energy_interface: nothing found; larger weights or a smaller feedback_bound may help"
    )


def _norm(M) -> float:
    v = float(np.linalg.norm(M, 2)) if M.size else 0.0
    return v if v > 0 else 1.0


def _refuse(concrete, abstract, bound) -> None:
    """The core's checks of the two systems, before the search."""
    from dataclasses import replace

    from ..core.relation.energy import _check_abstraction
    from ..core.system.statespace import LinearSystem

    n = sum(s.n_x for s in (concrete, abstract) if isinstance(s, LinearSystem))
    any_storage = replace(bound, storage=np.eye(max(n, 1)))
    interface = EnergyInterface(np.zeros((1, 1)), np.zeros((1, 1)), 1)
    _check_abstraction(concrete, abstract, _record(any_storage, interface))


def energy_abstraction(
    concrete,
    *,
    gap_weight: float,
    input_weight: float,
    feedback_bound: float,
    virtual_weight: float,
    rate: float,
    disturbance_weight: float | None = None,
    external: int = 1,
    order: int | None = None,
    basis=None,
    B=None,
    driven: bool = False,
) -> EnergyAbstraction:
    """A smaller system with its interface (the source's Sec. V; differences in the module text).

    The weights are those of :func:`energy_interface`. ``rate`` :math:`r > 0` limits how fast the
    abstraction forgets: :math:`A_a Y_a + Y_a A_a^\\top \\succeq -2 r Y_a` for the block :math:`Y_a`
    of the inverse storage, so no eigenvalue of :math:`A_a` has a real part below :math:`-r` (up to
    the rounding of the solver). Without such a limit an abstraction so strongly damped that no
    controller moves it would do. It must be able to beat the feedbacks that are allowed: take
    :math:`r` well above :math:`\\sqrt{\\rho}\\,\\|B_a\\|`.

    ``basis`` :math:`\\Pi`, one column per abstract state, says which concrete state
    :math:`\\Pi x_a` belongs to :math:`x_a`; then :math:`C_a = C_c \\Pi`. None takes it from Thm. 2:
    the matrix :math:`\\Phi` of least trace, for outputs that the abstraction can really reach, cut
    to at most ``order`` directions (default: the number of outputs). Its first states are then
    the outputs, :math:`C_a = (I, 0)`. Fewer directions are returned when :math:`\\Phi` has fewer.
    ``B`` is :math:`B_a`, which the source leaves free (default: the identity).

    ``driven``: whether the interface may also move the abstraction, by a disturbance :math:`d_a`
    with one entry per abstract state, as in the source. Then :math:`y_a` is no longer what the
    abstract controller alone produces, and the interface may do nothing at all (:math:`u_c = 0`,
    R-0164 item 7): look at the rows of ``interface.K`` that belong to :math:`u_c`.

    A concrete system without an ``output_space`` gets the whole space as one in the result.

    With a large ``virtual_weight`` the bound pays for nearly all that :math:`v_a` does, and the
    interface may be almost 0 also without :math:`d_a`: compare the size of ``interface.K``.

    Raises :class:`~ddma.numerics.certificates.CertificateError` when nothing passes the check,
    which is no proof that there is no such abstraction."""
    import cvxpy as cp

    from ..core import Box, ContinuousTime, LinearSystem

    _need_sdp()
    bound = _bound(gap_weight, input_weight, feedback_bound, external, virtual_weight,
                   disturbance_weight)  # fmt: skip
    if not (np.isfinite(rate) and rate > 0):
        raise ValueError("rate must be finite and > 0")
    k = bound.external
    if not isinstance(concrete, LinearSystem) or concrete.E is None or concrete.n_w < k:
        raise ValueError(f"the concrete system must be linear with at least {k} columns in E")

    concrete = _with_outputs(concrete)

    def whole(n):
        return Box([-np.inf] * n, [np.inf] * n)

    def small(Aa, Ba, Ca, Ea):
        spaces = [whole(m) for m in (len(Aa), Ba.shape[1], len(Ca))]
        return LinearSystem(Aa, Ba, C=Ca, E=Ea, time=ContinuousTime(), state_space=spaces[0],
                            input_space=spaces[1], output_space=spaces[2])  # fmt: skip

    p = len(concrete.C)
    _refuse(concrete, small(-np.eye(1), np.eye(1), np.ones((p, 1)), np.zeros((1, k))), bound)
    A, Bc, C, Ec, Fc = _parts(concrete, k)
    n, mc = len(A), Bc.shape[1]
    T = _mix(bound, k)
    Fd = Fc / np.sqrt(bound.disturbance_weight or 1.0)
    # units: time in 1 / rate, every signal in units of its weight, the states balanced
    outside = np.hstack([Ec / np.sqrt(bound.input_weight), Fd]) / rate
    size = _balance(A / rate, outside, C)
    As, Cs = A * np.outer(1 / size, size) / rate, C * size
    Bs = Bc / size[:, None] / rate
    unit = 1 / _norm(Bs)
    Bs = Bs * unit
    if basis is None:
        order = p if order is None else int(order)
        if order < p:
            raise ValueError(f"order must be at least the number of outputs, {p}")
        reach = 1.0 if B is None else _norm(np.asarray(B, float))
        need = reach**2 / (2 * rate**2 * bound.virtual_weight)
        Pi = _find_basis(As, Bs, Cs, Ec / size[:, None] / rate, bound, need, order)
        Pi = size[:, None] * Pi
        # coordinates whose first entries are the outputs
        Ca = C @ Pi
        null = np.linalg.svd(Ca)[2][p:].T
        Pi = Pi @ np.hstack([np.linalg.pinv(Ca), null])
        Ca = np.eye(p, Pi.shape[1])
    else:
        Pi = np.asarray(basis, float)
        Pi = Pi[:, None] if Pi.ndim == 1 else Pi
        if Pi.ndim != 2 or len(Pi) != n or not np.all(np.isfinite(Pi)):
            raise ValueError(f"basis must be a finite matrix with {n} rows")
        if np.linalg.matrix_rank(Pi / size[:, None]) < Pi.shape[1]:
            raise ValueError("the columns of basis must be linearly independent")
        if order is not None and order != Pi.shape[1]:
            raise ValueError("order and basis disagree")
        Ca = C @ Pi
        if not np.any(np.abs(Ca) > 1e-12 * (np.abs(C) @ np.abs(Pi))):
            raise ValueError("C @ basis is 0: the abstraction would have no output")
    na = Pi.shape[1]
    Ba = np.eye(na) if B is None else np.asarray(B, float)
    if Ba.ndim != 2 or len(Ba) != na or not np.all(np.isfinite(Ba)):
        raise ValueError(f"B must be a finite matrix with {na} rows")

    small_size = 1 / np.linalg.norm(Pi / size[:, None], axis=0)
    Ps = Pi / size[:, None] * small_size
    Bas = Ba / small_size[:, None] / rate
    vb, N = Bas / np.sqrt(bound.virtual_weight), np.sqrt(bound.feedback_bound) * np.diag(small_size)
    ratio = np.sqrt(_norm(N) / _norm(Bas))
    M, N = Bas * ratio, N / ratio
    root = np.sqrt(bound.input_weight)
    last = "the solver found nothing"
    for strict in _STRICT:
        # blocks of the joint system in the coordinates (x_c - Pi x_a, x_a)
        S = cp.Variable((n, n), symmetric=True)
        Y = cp.Variable((na, na), symmetric=True)
        X = cp.Variable((na, na))  # A_a Y
        Z1, Z2 = cp.Variable((mc, n)), cp.Variable((mc, na))
        H = cp.Variable((na, n)) if driven else np.zeros((na, n))
        G, Ea, a = cp.Variable((mc, k)), cp.Variable((na, k)), cp.Variable()
        ee = As @ S + Bs @ Z1 - Ps @ H
        ea = As @ Ps @ Y + Bs @ Z2 - Ps @ X + H.T - a * (Ps @ M @ M.T)
        aa = X + X.T + a * (M @ M.T)
        state = cp.bmat([[ee + ee.T + a * (Ps @ M @ M.T @ Ps.T), ea], [ea.T, aa]])
        Es = Ec / size[:, None] / rate
        w = cp.vstack([
            Es @ T[:k] + (Bs @ G - Ps @ Ea) @ (T[k:] * root), Ea @ (T[k:] * root)
        ])  # fmt: skip
        dist = np.vstack([-Ps @ vb, vb])
        if disturbance_weight and Fd.shape[1]:
            fd = np.vstack([Fd / size[:, None] / rate, np.zeros((na, Fd.shape[1]))])
            dist = np.hstack([fd, dist])
        zero = np.zeros((n, na))
        storage = cp.bmat([[S, zero], [zero.T, Y]])
        gains = cp.hstack([Z1, Z2])
        if driven:
            gains = cp.vstack([gains, cp.hstack([H, np.zeros((na, na))])])
        problem = _program(
            state, w, dist, cp.vstack([S @ Cs.T, np.zeros((na, p))]), cp.vstack([zero, Y @ N.T]),
            a, gains, storage, [X + X.T + 2 * Y >> 0], strict,
        )  # fmt: skip
        if not _solve(problem):
            continue
        Si, Yi = np.linalg.inv(S.value), np.linalg.inv(Y.value)
        # back to the units of the system
        K11 = unit * (Z1.value @ Si) / size
        K12 = unit * (Z2.value @ Yi) / small_size - K11 @ Pi
        Aa = rate * (X.value @ Yi) * np.outer(small_size, 1 / small_size)
        E1 = rate * small_size[:, None] * Ea.value * root
        G1 = unit * G.value * root
        if driven:
            K21 = rate * small_size[:, None] * (H.value @ Si) / size
            K = np.block([[K11, K12], [K21, -K21 @ Pi]])
            G1 = np.vstack([G1, np.zeros((na, k))])
            E1 = np.hstack([E1, np.eye(na)])
        else:
            K = np.hstack([K11, K12])
        R = np.hstack([np.eye(n), -Pi])
        P = R.T @ (Si / np.outer(size, size)) @ R
        P[n:, n:] += Yi / np.outer(small_size, small_size)
        found = _finish(concrete, small(Aa, Ba, Ca, E1), bound, K, G1, P / rate, {"basis": Pi},
                        bool(Fc.shape[1]) and disturbance_weight is None)  # fmt: skip
        if found is not None:
            return found
        last = "the numbers of the solver fail the exact check"
    raise CertificateError(
        f"energy_abstraction: {last}; larger weights or rate, a smaller feedback_bound, another "
        "basis or order may help"
    )


def _find_basis(A, B, C, E, bound, need, order) -> np.ndarray:
    """An orthonormal basis for the abstraction, in scaled units: Thm. 2 of the source with
    W = c Phi C_c^T, which makes C_a = C_c Pi, and least trace in place of the rank condition.
    ``need`` is the size of C Phi C^T from which the abstraction can carry its inputs."""
    import cvxpy as cp

    n, p, k = len(A), len(C), E.shape[1]
    g, d = bound.gap_weight, bound.input_weight
    q = d * (2 * g + d) / (g + d)  # w_a, whose matrix is free, eliminated
    u, s, _ = np.linalg.svd(B)
    free = u[:, int(np.sum(s > 1e-12 * max(s.max(initial=0.0), 1e-300))) :]
    E = E / np.sqrt(q)
    S, Phi = cp.Variable((n, n), symmetric=True), cp.Variable((n, n), symmetric=True)
    cons = [S >> 1e-6 * np.eye(n), Phi >> 0, C @ Phi @ C.T >> need * np.eye(p)]
    if free.shape[1]:
        X = A @ (S + Phi)
        top = free.T @ (X + X.T + Phi) @ free
        side = cp.hstack([free.T @ E, free.T @ S @ C.T])
        big = cp.bmat([[top, side], [side.T, -np.eye(k + p)]])
        cons.append((big + big.T) / 2 << -1e-6 * np.eye(big.shape[0]))
    if not _solve(cp.Problem(cp.Minimize(cp.trace(Phi)), cons)):
        raise CertificateError(
            "energy_abstraction: no basis found by Thm. 2 with least trace; give a basis, or "
            "larger weights"
        )
    w, V = np.linalg.eigh((Phi.value + Phi.value.T) / 2)
    w, V = w[::-1][:order], V[:, ::-1][:, :order]
    keep = max(int(np.sum(w > 1e-4 * w[0])), p)
    return V[:, :keep]
