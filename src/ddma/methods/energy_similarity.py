"""Comparing two stable linear systems by the energy of their inputs: the
:math:`(\\gamma, \\delta)`-similarity of Pirastehzad, van der Schaft and Besselink 2024
(`pirastehzad2024comparison`; theory page ``R-0164``).

The question: can one component replace another? Two linear systems in continuous time,

.. math::

   \\dot x_i = A_i x_i + B_i u_i + E_i d_i,\\quad y_i = C_i x_i,\\qquad i = c, a,

are both stable, their inputs :math:`u_c, u_a` need not agree, and each has a disturbance. For every
behaviour of the first there is to be one of the second, by a choice of :math:`d_a`, with

.. math::

   \\|y_c - y_a\\|^2 \\le \\gamma \\|u_c - u_a\\|^2 + \\delta (\\|u_c\\|^2 + \\|u_a\\|^2)
   + \\mu \\|d_c\\|^2 - \\eta \\|d_a\\|^2

in energies (integrals of squares). :func:`energy_similarity` finds such numbers, the answer
:math:`d_a = F x`, :math:`x = (x_c, x_a)`, and a storage matrix :math:`P`;
:func:`check_energy_similarity` checks any candidate.

**How.** The source tests given numbers by a linear matrix inequality in :math:`X = P^{-1}` and
:math:`\\Pi = F X` (Thm. 2, eq. (27a)). ddma solves the equivalent Riccati equation [elementary]:
the answer that makes the inequality easiest for a given :math:`P` is :math:`F = -\\eta^{-1}
B^\\top P` (complete the square in :math:`d_a`), and with it the inequality reads

.. math::

   A^\\top P + P A + C^\\top C + P \\bigl(\\bar E \\bar Q(\\gamma, \\delta)^{-1} \\bar E^\\top
   + \\mu^{-1} E_c E_c^\\top - \\eta^{-1} B B^\\top\\bigr) P \\prec 0,

with :math:`E_c, B` standing for the columns of :math:`d_c, d_a` in the joint system. No
semidefinite solver is needed, and stiff systems (the source's example has rates from 0.02 to
1000) are no problem. Lower :math:`\\delta, \\mu` and higher :math:`\\eta` only make it harder,
so a bisection finds the best value of each.

**What to look at.** :math:`\\gamma` and :math:`\\delta` do not count what the answer spends, and
may be small for a poor model (R-0164, item 5). Give the same ``answer_weight`` to models that
are compared.

The result does not rest on the solver of the equation: the inequality is checked in exact
arithmetic on the stored numbers. So is the stability of the abstraction, which the definition
asks for, when a Lyapunov matrix for it passes such a check.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from ..core.relation.energy import EnergyBound
from ..numerics.certificates import CertificateError

__all__ = ["EnergySimilarity", "check_energy_similarity", "energy_similarity"]

_STABLE = "the abstraction without inputs is stable: eigenvalues of A in double precision"


def _record(bound):
    """The core's relation with this bound."""
    from ..core import EnergyDistance, Precision, Relation

    return Relation("energy_similarity", "concrete", EnergyDistance(), Precision(bound))


def _matrices(system):
    """A, B, C, E; E has no columns without disturbance."""
    E = np.zeros((system.n_x, 0)) if system.E is None else np.asarray(system.E, float)
    return (*(np.asarray(M, float) for M in (system.A, system.B, system.C)), E)


def _joint(concrete, abstract):
    """The joint system of the source, eqs. (8), (32): x = (x_c, x_a), the output gap C x, the
    inputs (u_c, u_a) through Eu, the disturbance d_c through Ed, the answer d_a through B. The core
    checks the systems (:class:`~ddma.core.RelationError`)."""
    from ..core.relation.energy import _check_similarity
    from ..core.system.statespace import LinearSystem

    states = sum(s.n_x for s in (concrete, abstract) if isinstance(s, LinearSystem))
    any_bound = EnergyBound(1, 1, storage=np.eye(max(states, 1)))
    _check_similarity(concrete, abstract, _record(any_bound))
    Ac, Bc, Cc, Ec = _matrices(concrete)
    Aa, Ba, Ca, Ea = _matrices(abstract)
    nc, na, m = len(Ac), len(Aa), Bc.shape[1]
    A = np.block([[Ac, np.zeros((nc, na))], [np.zeros((na, nc)), Aa]])
    Eu = np.block([[Bc, np.zeros((nc, m))], [np.zeros((na, m)), Ba]])
    Ed = np.vstack([Ec, np.zeros((na, Ec.shape[1]))])
    B = np.vstack([np.zeros((nc, Ea.shape[1])), Ea])
    return A, B, np.hstack([Cc, -Ca]), Eu, Ed


def _inequality(joint, bound: EnergyBound, F, P):
    """Minus the matrix of :func:`check_energy_similarity`, with the arithmetic of the entries of
    its arguments (floats, or fractions in arrays of objects)."""
    A, B, C, Eu, Ed = joint
    n, m, q = len(A), Eu.shape[1] // 2, Ed.shape[1]
    number = type(P.flat[0])
    g, d = number(bound.gap_weight), number(bound.input_weight)
    I = np.eye(m, dtype=int)  # noqa: E741
    AF = A + B @ F if B.shape[1] else A
    X = P @ AF
    X = X + X.T + C.T @ C
    if B.shape[1]:
        X = X + number(bound.answer_weight) * (F.T @ F)
    M = np.zeros((n + 2 * m + q,) * 2, dtype=P.dtype)
    M[:n, :n] = -X
    W = -(P @ np.hstack([Eu, Ed]))
    M[:n, n:], M[n:, :n] = W, W.T
    M[n : n + 2 * m, n : n + 2 * m] = np.block([[(g + d) * I, -g * I], [-g * I, (g + d) * I]])
    if q:
        M[n + 2 * m :, n + 2 * m :] = number(bound.disturbance_weight) * np.eye(q, dtype=int)
    return M


def _positive_definite(S) -> bool:
    """Whether a symmetric matrix of fractions is positive definite, by its pivots, in exact
    arithmetic."""
    S = [list(row) for row in S]
    for i in range(len(S)):
        if not S[i][i] > 0:
            return False
        for j in range(i + 1, len(S)):
            f = S[j][i] / S[i][i]
            if f:
                for k in range(j, len(S)):
                    S[j][k] = S[k][j] = S[j][k] - f * S[i][k]
    return True


def _fractions(M) -> np.ndarray:
    """The same numbers as fractions, without rounding."""
    M = np.asarray(M, float)
    return np.array([Fraction(float(v)) for v in M.ravel()], dtype=object).reshape(M.shape)


def _exact(joint, bound, F, P) -> bool:
    """:func:`check_energy_similarity` for the matrices of the joint system."""
    P = _fractions(P)
    return _positive_definite(P) and _positive_definite(
        _inequality([_fractions(M) for M in joint], bound, _fractions(F), P)
    )


def _margin(joint, bound, F, P) -> float:
    """The smallest eigenvalue in double precision of the two matrices that must be positive
    definite, each scaled to a diagonal of ones."""
    low = []
    for S in (P, _inequality(joint, bound, F, P)):
        if not (np.all(np.isfinite(S)) and np.all(np.diag(S) > 0)):
            return -np.inf
        s = 1 / np.sqrt(np.diag(S))
        low.append(np.linalg.eigvalsh(S * np.outer(s, s))[0])
    return float(min(low))


def check_energy_similarity(concrete, abstract, bound: EnergyBound, feedback=None) -> bool:
    """Whether given numbers, an answer :math:`d_a = F (x_c, x_a)` (``feedback``) and a storage
    satisfy the inequality of Thm. 2 of the source, in the form of its eq. (26) with
    :math:`\\mu` and :math:`\\eta` written out:

    .. math::

       \\begin{pmatrix} A_F^\\top P + P A_F + C^\\top C + \\eta F^\\top F & P \\bar E & P E_c \\\\
       \\cdot & -\\bar Q(\\gamma, \\delta) & 0 \\\\ \\cdot & \\cdot & -\\mu I
       \\end{pmatrix} \\prec 0,
       \\qquad P \\succ 0.

    Decided in exact arithmetic on the numbers as stored, without a solver: True is a proof for
    them.
    ``bound`` must have a storage and the weights of the disturbances that exist."""
    joint = _joint(concrete, abstract)
    n, k = len(joint[0]), joint[1].shape[1]
    F = np.zeros((k, n)) if feedback is None else np.asarray(feedback, float)
    if F.shape != (k, n) or not np.all(np.isfinite(F)):
        raise ValueError(f"feedback must be a finite {k} x {n} matrix")
    P = bound.storage
    if P is None or len(P) != n:
        raise ValueError("the bound needs a storage for the states of both systems")
    if (k and bound.answer_weight is None) or (
        joint[4].shape[1] and bound.disturbance_weight is None
    ):
        raise ValueError("give the weights of the disturbances that the systems have")
    return _exact(joint, bound, F, P)


@dataclass(frozen=True, eq=False)
class EnergySimilarity:
    """A checked :math:`(\\gamma, \\delta)`-similarity (:func:`energy_similarity`).

    - ``concrete``, ``abstract``: the systems;
    - ``bound``: the numbers and the storage (:class:`~ddma.core.EnergyBound`);
    - ``feedback``: :math:`F` of the answer :math:`d_a = F (x_c, x_a)` (no rows when the abstraction
      has no disturbance);
    - ``margin``: how far the two matrices of the check are from singular (smallest eigenvalue with
      the diagonal scaled to ones, double precision; the check itself is exact);
    - ``info``: the ``slack``, and the weights that are ``unbounded`` (no best value, or one too
      small to resolve; see :func:`energy_similarity`)."""

    concrete: object
    abstract: object
    bound: EnergyBound
    feedback: np.ndarray
    margin: float
    info: dict = field(default_factory=dict)

    def simulate(self, times, u_c, u_a, d_c=None, x0=None) -> dict:
        """Both systems with the answer :math:`d_a = F x`, for signals sampled at evenly spaced
        ``times`` (one row per instant) and held until the next; exact at the instants for such
        signals. ``x0``: the first states :math:`(x_c, x_a)`, as a pair or one vector (default
        zero). Returns the states ``x``, the outputs ``y_c``, ``y_a``, the answer ``d_a``, and
        ``energies`` with ``gap`` (estimated by the trapezoidal rule), ``total``, the right-hand
        side of the bound for the held signals without the term of the answer, and ``peak``, its
        bound on the gap at every instant. The answer can move much faster than the instants: its
        energy cannot be read off its samples then."""
        from ..core.system.exponential import matrix_exponential

        A, B, C, Eu, Ed = _joint(self.concrete, self.abstract)
        t = np.asarray(times, float)
        h, near = np.diff(t), 8 * np.finfo(float).eps * float(np.abs(t).max(initial=0.0))
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.all(np.isfinite(t))
            or not (np.all(h > 0) and np.allclose(h, h[0], rtol=1e-6, atol=near))
        ):
            raise ValueError("times must be evenly spaced and increasing")
        step = float(t[-1] - t[0]) / (len(t) - 1)  # not h[0], which is rounded for large times

        def signal(v, k, name):
            v = np.zeros((len(t), k)) if v is None else np.asarray(v, float)
            v = v[:, None] if v.ndim == 1 else v
            if v.shape != (len(t), k):
                raise ValueError(f"{name} needs one row per instant and {k} columns")
            return v

        m = Eu.shape[1] // 2
        uc, ua = signal(u_c, m, "u_c"), signal(u_a, m, "u_a")
        dc = signal(d_c, Ed.shape[1], "d_c")
        n, W = len(A), np.hstack([uc, ua, dc])
        G = np.hstack([Eu, Ed])
        top = np.hstack([A + B @ self.feedback, G])
        M = matrix_exponential(np.vstack([top, np.zeros((G.shape[1], top.shape[1]))]) * step)[:n]
        X = np.zeros((len(t), n))
        if x0 is not None:
            whole = np.isscalar(x0) or all(np.isscalar(v) for v in x0)
            parts = [np.ravel(np.asarray(v, float)) for v in ([x0] if whole else x0)]
            first = np.concatenate(parts)
            nc = self.concrete.n_x
            if len(first) != n or (len(parts) == 2 and len(parts[0]) != nc):
                raise ValueError(f"x0 needs the {n} first states of both systems")
            X[0] = first
        for i in range(len(t) - 1):
            X[i + 1] = M @ np.r_[X[i], W[i]]
        nc = self.concrete.n_x
        yc, ya = X[:, :nc] @ self.concrete.C.T, X[:, nc:] @ self.abstract.C.T

        def held(v):
            return float(np.sum(v[:-1] ** 2) * step)

        parts = dict(input_gap=held(uc - ua), inputs=held(uc) + held(ua), disturbance=held(dc),
                     start=self.bound.start_cost(X[0, :nc], X[0, nc:]))  # fmt: skip
        g = np.sum((yc - ya) ** 2, axis=1)
        energies = {
            "gap": float(np.sum(g[1:] + g[:-1]) * step / 2),
            "total": self.bound.total(**parts),
            "peak": self.bound.peak(self.concrete.C, self.abstract.C, **parts),
        }
        return {"x": X, "y_c": yc, "y_a": ya, "d_a": X @ self.feedback.T, "energies": energies}

    def as_abstraction(self):
        """The record: relation ``energy_similarity`` with its guarantee (R-0164). Checks the
        inequality again."""
        from ..core import (
            Abstraction,
            Assumption,
            Citation,
            Guarantee,
            Method,
            RelationHolds,
        )

        if not check_energy_similarity(self.concrete, self.abstract, self.bound, self.feedback):
            raise CertificateError("energy_similarity: the numbers fail the check")
        r = _record(self.bound)
        key = "pirastehzad2024comparison"
        stable = Assumption("abstraction_stable", _STABLE, certified=False)
        proven = not len(self.feedback) or _stable(self.abstract.A)
        g = Guarantee(
            RelationHolds(r),
            assumptions=() if proven else (stable,),
            sources=(Citation(key, "Thm. 2, Lemma 4, Remark 7"),),
            results=("R-0164",),
        )
        method = Method(
            "ddma.methods.energy_similarity",
            sources=(Citation(key, "Thm. 2"),),
            parameters={"margin": self.margin},
        )
        return Abstraction(self.concrete, self.abstract, r, (g,), method)


def energy_similarity(
    concrete,
    abstract,
    *,
    gap_weight: float,
    input_weight: float | None = None,
    disturbance_weight: float | None = None,
    answer_weight: float | None = None,
    slack: float = 0.01,
) -> EnergySimilarity:
    """Find a :math:`(\\gamma, \\delta)`-similarity of two stable linear systems.

    ``gap_weight`` is :math:`\\gamma`. Each other weight is kept as given, or optimised when
    None, one after the other: the smallest ``input_weight`` :math:`\\delta`, then the largest
    ``answer_weight`` :math:`\\eta` (the answer that spends least), then the smallest
    ``disturbance_weight`` :math:`\\mu`. Every optimised number is moved away from its best value
    by the relative ``slack`` (rarely up to four times that, or none, where the equation fails),
    which leaves room for the next step and for the check. When the
    abstraction has a disturbance, ``input_weight`` or ``answer_weight`` must be given: with both
    open, :math:`\\delta` may have no smallest value (R-0164, item 5).

    A :math:`\\delta` or :math:`\\eta` without a best value (:math:`\\delta` for two equal
    systems when :math:`\\gamma` is at least their squared gain, :math:`\\eta` when no answer is
    needed), or with one too small to resolve, stops where the search ends or rounding takes
    over, and is named in ``info["unbounded"]``. So is :math:`\\mu` when the search reaches its
    end; for a :math:`d_c` that never reaches the output it can stop at the level of rounding
    without being named. After another weight was optimised, :math:`\\mu` depends strongly on the
    slack: the closer the other is to its limit, the larger :math:`\\mu`. A state that is slower
    than the others by 9 orders of magnitude can make the numbers larger than needed.

    "Smallest" is among answers :math:`d_a = F x` (the form of the source, which suffices for its
    question whether a similarity exists) and up to rounding: a bisection on the equation of the
    module text, whose every "yes" passed :func:`check_energy_similarity`.

    Raises :class:`~ddma.numerics.certificates.CertificateError` when nothing is found up to very
    large weights. That is no proof that no such relation exists."""
    if not 1e-9 <= slack < 1:
        raise ValueError("slack must be at least 1e-9 and less than 1")
    joint = _joint(concrete, abstract)
    k, q = joint[1].shape[1], joint[4].shape[1]
    gap_weight = float(gap_weight)
    given = EnergyBound(gap_weight, input_weight or 1, disturbance_weight, answer_weight)
    if input_weight is not None:
        given = replace(given, input_weight=input_weight)
    if not q:
        given = replace(given, disturbance_weight=None)
    if not k:
        given = replace(given, answer_weight=None)
    elif input_weight is None and answer_weight is None:
        raise ValueError(
            "the abstraction has a disturbance, so input_weight may have no smallest value "
            "(R-0164, item 5): give input_weight or answer_weight"
        )
    normal, units, rate = _normal(joint)
    sizes = [units * size for size in _state_sizes(normal)]

    def attempt(bound, strict=(1e-7, 1e-9)):
        """A feedback and a storage for these numbers that pass the check, or None. An unknown
        weight of d_c counts as infinite: the disturbance is left out. The search asks for a little
        more than the definition (``strict``), so that weights with slack pass again."""
        if q and bound.disturbance_weight is None:
            free = (*joint[:4], joint[4][:, :0])
        else:
            free = joint
        found = (_solve(free, bound, size, rate, strict) for size in sizes)
        return next((f for f in found if f is not None), None)

    def best(name, bound, up):
        """The bound with the smallest (``up`` False: largest) value of a weight, with slack."""

        def ok(v):
            return attempt(replace(bound, **{name: v})) is not None

        good, bad, v = None, None, start[name]
        down = not up
        for _ in range(16):  # steps of 100 until one value passes and a harder one fails
            if ok(v):
                good = v
                if bad is not None:
                    break
                v = v * 100 if down else v / 100
            else:
                bad = v
                if good is not None:
                    break
                v = v / 100 if down else v * 100
        if good is None:
            raise CertificateError(
                f"energy_similarity: nothing found for {name} from {start[name]:.1g} "
                f"{'down' if down else 'up'} to {bad:.1g}; other weights may help, or "
                "other units if the outputs are very small"
            )
        if bad is None or (name == "input_weight" and good < 1e-7 * reach[0]):
            unbounded.append(name)
        while bad is not None and abs(good / bad - 1) > slack / 10:
            mid = np.sqrt(good * bad)
            good, bad = (mid, bad) if ok(mid) else (good, mid)
        # near the limit the equation can also fail for a weaker value: take one that passed
        for room in (1 + slack, 1 + 2 * slack, 1 + 4 * slack, 1.0):
            v = float(good * room if up else good / room)
            if room == 1 or ok(v):
                return replace(bound, **{name: v})

    # where the searches start: energies of the outputs that each signal can cause
    reach = [_output_size(normal, G) for G in (normal[3], normal[4], normal[1])]
    unit = gap_weight / reach[0]
    start = {"input_weight": gap_weight, "disturbance_weight": unit * reach[1],
             "answer_weight": unit * reach[2]}  # fmt: skip
    unbounded: list = []
    bound = given
    if input_weight is None:
        bound = best("input_weight", bound, True)
    if k and answer_weight is None:
        bound = best("answer_weight", bound, False)
    if q and disturbance_weight is None:
        bound = best("disturbance_weight", bound, True)
    found = attempt(bound, 10.0 ** np.arange(-1.0, -11.1, -0.5))
    if found is None:
        raise CertificateError(
            "energy_similarity: nothing found for these weights; larger gap, input or disturbance "
            "weights or a smaller answer weight may help"
        )
    F, P, margin = found
    try:
        bound = replace(bound, storage=P)
    except ValueError as e:  # positive definite in exact arithmetic, not for the core's check
        raise CertificateError(
            f"energy_similarity: the storage is too close to singular: {e}"
        ) from e
    if not check_energy_similarity(concrete, abstract, bound, F):  # pragma: no cover
        raise CertificateError("energy_similarity: the result fails its check")
    info = {"slack": slack, "unbounded": tuple(unbounded)}
    return EnergySimilarity(concrete, abstract, bound, F, margin, info)


def _solve(joint, bound: EnergyBound, size, rate, strict):
    """``(F, P, margin)`` from the Riccati equation of the module text, or None. ``size`` scales
    the states and ``rate`` the time for the equation; the check is done in the units of the
    systems. The right-hand side 0 of the inequality is replaced by minus a small multiple, one of
    ``strict``, of the size of the output term."""
    from scipy.linalg import solve_continuous_are

    A, B, C, Eu, Ed = joint
    n, k, m = len(A), B.shape[1], Eu.shape[1] // 2
    As, Cs = A * np.outer(1 / size, size) / rate, C * size
    # every signal in units of its weight, so that the weights are -1 (inputs, d_c) and 1 (d_a); the
    # inputs by their mean, weight delta, and difference, weight 2 gamma + delta
    g, d = bound.gap_weight, bound.input_weight
    G = np.hstack([
        (Eu[:, :m] + Eu[:, m:]) / np.sqrt(2) / np.sqrt(d),
        (Eu[:, :m] - Eu[:, m:]) / np.sqrt(2) / np.sqrt(2 * g + d),
        Ed / np.sqrt(bound.disturbance_weight or 1.0),
        B / np.sqrt(bound.answer_weight or 1.0),
    ]) / size[:, None] / rate  # fmt: skip
    R = np.diag(np.r_[-np.ones(2 * m + Ed.shape[1]), np.ones(k)])
    S = Cs.T @ Cs
    found = []
    for eps in strict:
        try:
            P = solve_continuous_are(As, G, S + eps * np.trace(S) * np.eye(n), R)
        except (np.linalg.LinAlgError, ValueError):
            continue
        P = (P + P.T) / 2 / np.outer(size, size) / rate
        P = (P + P.T) / 2
        F = -(B.T @ P) / bound.answer_weight if k else np.zeros((0, n))
        margin = _margin(joint, bound, F, P)
        if margin > -1e-12:  # close calls are left to the exact check
            found.append((margin, F, P))
    for margin, F, P in sorted(found, key=lambda v: -v[0]):
        if _exact(joint, bound, F, P):
            return F, P, margin
    return None


def _stable(A) -> bool:
    """Whether a Lyapunov matrix from double precision proves exactly that A is Hurwitz."""
    from scipy.linalg import matrix_balance, solve_continuous_lyapunov

    # the balanced matrix only proposes L; the check scales the given one, without rounding
    A = np.asarray(A, float)
    balanced, (d, _) = matrix_balance(A, permute=False, separate=True)
    if not (np.all(np.isfinite(balanced)) and np.all(np.isfinite(d)) and np.all(d > 0)):
        return False
    L = solve_continuous_lyapunov(balanced.T, -np.eye(len(A)))
    if not np.all(np.isfinite(L)):
        return False
    d, L = _fractions(d), _fractions((L + L.T) / 2)
    A = _fractions(A) * d[None, :] / d[:, None]
    return _positive_definite(L) and _positive_definite(-(L @ A + A.T @ L))


def _output_size(joint, G) -> float:
    """The energy of the output gap under unit impulses in the columns of G (1 if there is none)."""
    from scipy.linalg import solve_continuous_lyapunov

    A, _, C, _, _ = joint
    v = float(np.trace(C @ solve_continuous_lyapunov(A, -G @ G.T) @ C.T)) if G.size else 0.0
    return v if v > 0 else 1.0


def _normal(joint) -> tuple:
    """The joint system in units of its own, with the sizes of its states and its rate: A is
    balanced and its rates have the geometric mean 1."""
    from scipy.linalg import matrix_balance

    A, B, C, Eu, Ed = joint
    _, (size, _) = matrix_balance(A, permute=False, separate=True)
    rate = float(np.exp(np.mean(np.log(np.abs(np.linalg.eigvals(A * np.outer(1 / size, size)))))))
    A = A * np.outer(1 / size, size) / rate
    B, Eu, Ed = (M / size[:, None] / rate for M in (B, Eu, Ed))
    return (A, B, C * size, Eu, Ed), size, rate


def _state_sizes(joint) -> list:
    """For a system in its own units (:func:`_normal`), the size of each state under white inputs,
    the root of the diagonal of the reachability Gramian; 1 for a state that no input reaches.
    Whether a very small number means "not reached" or comes from the units cannot be told, so both
    readings are returned when they differ."""
    from scipy.linalg import solve_continuous_lyapunov

    A, B, _, Eu, Ed = joint
    # every signal in units in which it moves the outputs as much as the others
    G = np.hstack([K / np.sqrt(_output_size(joint, K)) for K in (B, Eu, Ed)])
    w = np.diag(solve_continuous_lyapunov(A, -G @ G.T))
    top = float(np.max(w, initial=0.0))
    if not top > 0:
        return [np.ones(len(A))]
    out = [np.sqrt(np.where(w > least * top, w, 1.0)) for least in (1e-12, 0.0)]
    return out[:1] if np.array_equal(*out) else out
