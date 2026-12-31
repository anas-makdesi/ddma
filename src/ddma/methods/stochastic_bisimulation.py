"""Simplifying random systems in continuous time with a bound for the whole run
(Julius and Pappas 2009, `julius2009approximations`; theory register R-0110).

A random linear system

.. math:: dx = A x\\,dt + \\sum_i F_i x\\,dB_i + \\sum_j R_j x\\,dp_j, \\qquad y = C x

(:class:`~ddma.core.LinearJumpDiffusion`; the source's *jump linear stochastic system*) is
replaced by a simpler one: fewer states (:func:`keep_states`), no Brownian noise
(:func:`without_noise`), no jumps (:func:`without_jumps`), or any other system with the same
outputs. Both run on the same noise. A *stochastic bisimulation function* is
:math:`\\phi(x_1, x_2) = x^\\top M x`, :math:`x = (x_1, x_2)`, with

.. math:: M - C^\\top C \\succeq 0, \\qquad Q(M) \\preceq 0

(eqs. (39), (40), with :math:`C = [C_1\\ {-C_2}]`; :math:`x^\\top Q(M) x` is the average rate of
change of :math:`\\phi`, see :func:`~ddma.core.quadratic_condition`). Then for all times together
(Thm. 3)

.. math:: \\Pr\\bigl[\\sup_{t \\ge 0} \\|y_1(t) - y_2(t)\\| \\ge \\varepsilon\\bigr] \\le
    \\phi(x_1(0), x_2(0)) / \\varepsilon^2 ,

and a bound on the risk that the simpler system comes within :math:`\\varepsilon` of an unsafe set
bounds the risk of the original one (Thm. 7, :meth:`StochasticBisimulation.risk_bound`).

:func:`stochastic_bisimulation` finds the :math:`M` with the smallest bound for given starts by one
semidefinite program (CVXPY), repairs the solver's rounding, and checks the result again by
eigenvalues.

A *linear stochastic hybrid automaton* (:class:`LinearHybridAutomaton`, Sec. IV) jumps at random
between locations with different linear dynamics. :meth:`LinearHybridAutomaton.to_system` writes it
as one linear system with a block of states per location (eq. (46)).

Not covered, as in the source's computations: inputs (eq. (38)), and noise or jumps that do not
vanish at :math:`x = 0`. With such noise a quadratic function bounds the gap for all times only if
the noise cancels in the gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.certificate.supermartingale import DriftCondition, quadratic_condition
from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.stochastic_ct import LinearJump, LinearJumpDiffusion, joint_system
from ..numerics.certificates import CertificateError, sdp_available
from .approximate_bisimulation import LevelSetWitness, _common_output_space

__all__ = [
    "JP09",
    "LinearHybridAutomaton",
    "Location",
    "StochasticBisimulation",
    "Transition",
    "keep_states",
    "stochastic_bisimulation",
    "without_jumps",
    "without_noise",
]

JP09 = "julius2009approximations"

# ----------------------------------------------------------------------------- hybrid automata


def _square(M, name) -> np.ndarray:
    M = np.atleast_2d(np.array(M, dtype=float))
    if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.all(np.isfinite(M)):
        raise ValueError(f"{name} must be a finite square matrix, got shape {M.shape}")
    return M


@dataclass(frozen=True, eq=False)
class Location:
    """One location of a :class:`LinearHybridAutomaton`:
    :math:`dx = A x\\,dt + \\sum_i F_i x\\,dB_i`, :math:`y = C x`
    (`julius2009approximations`, eq. (43) and Remark 11). ``F``: one matrix, a sequence of them
    (one per Brownian motion), or None."""

    A: Any
    C: Any
    F: Any = None

    def __post_init__(self):
        A = _square(self.A, "A")
        C = np.atleast_2d(np.array(self.C, dtype=float))
        F = np.zeros((0, *A.shape)) if self.F is None else np.array(self.F, dtype=float)
        F = F[None] if F.ndim == 2 else F
        if C.ndim != 2 or C.shape[1] != len(A):
            raise ValueError(f"C must have {len(A)} columns, got shape {C.shape}")
        if F.ndim != 3 or F.shape[1:] != A.shape:
            raise ValueError(f"F must hold {len(A)} x {len(A)} matrices, got shape {F.shape}")
        for k, v in (("A", A), ("C", C), ("F", F)):
            v.setflags(write=False)
            object.__setattr__(self, k, v)


@dataclass(frozen=True, eq=False)
class Transition:
    """A random transition from location ``source`` to ``target`` (indices) at the constant
    rate ``rate``. The state lands **on** :math:`R x` (`julius2009approximations`, eq. (45);
    in a :class:`~ddma.core.LinearJump` the matrix says how far it moves). ``R = None``: the
    state is kept."""

    source: int
    target: int
    rate: float
    R: Any = None


@dataclass(frozen=True, eq=False)
class LinearHybridAutomaton:
    """A linear stochastic hybrid automaton (`julius2009approximations`, Sec. IV-A): inside a
    :class:`Location` the state follows a linear stochastic equation; each outgoing
    :class:`Transition` fires at its rate, and the first one to fire is taken.

    :meth:`to_system` gives the equivalent :class:`~ddma.core.LinearJumpDiffusion`, whose state
    stacks one block per location; only the block of the current location is not zero.
    """

    locations: tuple
    transitions: tuple = ()
    name: str = ""

    def __post_init__(self):
        L, T = tuple(self.locations), tuple(self.transitions)
        if not L or not all(isinstance(v, Location) for v in L):
            raise TypeError("locations must be a non-empty sequence of Location records")
        if len({v.C.shape[0] for v in L}) != 1:
            raise ValueError("every location needs the same number of outputs")
        done = []
        for t in T:
            if not isinstance(t, Transition):
                raise TypeError("transitions must be Transition records")
            if not all(0 <= int(k) < len(L) for k in (t.source, t.target)):
                raise ValueError(f"transition {t.source} -> {t.target}: no such location")
            want = (len(L[t.target].A), len(L[t.source].A))
            if t.R is None and want[0] != want[1]:
                raise ValueError(
                    f"transition {t.source} -> {t.target} changes the dimension: give R"
                )
            R = np.eye(want[0]) if t.R is None else np.atleast_2d(np.array(t.R, dtype=float))
            if R.shape != want:
                raise ValueError(f"R of {t.source} -> {t.target} must have shape {want}")
            done.append(Transition(int(t.source), int(t.target), float(t.rate), R))
        object.__setattr__(self, "locations", L)
        object.__setattr__(self, "transitions", tuple(done))

    def block(self, location: int) -> slice:
        """The entries of the stacked state that belong to ``location``."""
        if not 0 <= int(location) < len(self.locations):
            raise ValueError(f"no location {location}")
        n = [len(v.A) for v in self.locations]
        a = sum(n[: int(location)])
        return slice(a, a + n[int(location)])

    @property
    def n_x(self) -> int:
        """Dimension of the stacked state."""
        return sum(len(v.A) for v in self.locations)

    def state(self, location: int, x) -> np.ndarray:
        """The stacked state for the state ``x`` in ``location``."""
        out = np.zeros(self.n_x)
        b = self.block(location)
        out[b] = np.asarray(x, dtype=float).reshape(b.stop - b.start)
        return out

    def location_of(self, z) -> np.ndarray:
        """The location of stacked states (rows): the block with the largest entry. -1 for the
        zero state, which does not show its location."""
        Z = np.atleast_2d(np.asarray(z, dtype=float))
        size = np.stack(
            [np.abs(Z[:, self.block(i)]).max(axis=1) for i in range(len(self.locations))], axis=1
        )
        return np.where(size.max(axis=1) > 0, size.argmax(axis=1), -1)

    def to_system(self) -> LinearJumpDiffusion:
        """The automaton as one linear system (`julius2009approximations`, Sec. IV-B, eq. (46)):
        block-diagonal :math:`A` and :math:`F_i`, :math:`C = [C_1 \\dots C_L]`, and one kind of jump
        per transition, which moves the state by :math:`-x` in the source block and by :math:`R x`
        in the target block. The output has the law of the automaton's output for starts of the
        form :meth:`state`. A transition back to its own location moves the state by
        :math:`(R - I) x`."""
        n, m = self.n_x, max(len(v.F) for v in self.locations)
        A, F = np.zeros((n, n)), np.zeros((m, n, n))
        for i, v in enumerate(self.locations):
            b = self.block(i)
            A[b, b] = v.A
            F[: len(v.F), b, b] = v.F
        jumps = []
        for t in self.transitions:
            a, b = self.block(t.source), self.block(t.target)
            R = np.zeros((n, n))
            R[a, a] -= np.eye(a.stop - a.start)
            R[b, a] += t.R
            jumps.append(LinearJump(t.rate, R))
        if not jumps and m == 0:  # without any noise: one Brownian motion that does nothing
            F = np.zeros((1, n, n))
        return LinearJumpDiffusion(
            A=A,
            F=F if len(F) else None,
            C=np.hstack([v.C for v in self.locations]),
            jumps=tuple(jumps),
            state_space=_whole(n),
            input_space=_whole(0),
            name=self.name or "hybrid automaton",
        )


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


# ----------------------------------------------------------------------------- simpler systems


def _linear(system, name="system") -> LinearJumpDiffusion:
    """Check the class (25) of the source without inputs, eq. (38)."""
    if isinstance(system, LinearHybridAutomaton):
        system = system.to_system()
    if not isinstance(system, LinearJumpDiffusion) or not system.has_linear_output:
        raise TypeError(
            f"{name} must be a LinearJumpDiffusion with output C x, or a LinearHybridAutomaton"
        )
    if system.n_u or system.n_w:
        raise ValueError(
            f"{name} has inputs or disturbances: Julius and Pappas compute their function for "
            "systems without them (eq. (38)); for given ones use core.quadratic_condition"
        )
    if np.any(system.c) or np.any(system.G) or any(np.any(j.r) for j in system.jumps):
        raise ValueError(
            f"{name} has a constant drift, noise or jump term, which this method does "
            "not cover; use core.quadratic_condition, in general with a time horizon"
        )
    return system


def without_noise(system) -> LinearJumpDiffusion:
    """The same system without its Brownian noise (`julius2009approximations`, Sec. V-A.2)."""
    s = _linear(system)
    F = np.zeros((max(s.n_brownian, 1), s.n_x, s.n_x))
    return replace(s, F=F, G=None, name=f"{s.name or 'system'} without Brownian noise")


def without_jumps(system) -> LinearJumpDiffusion:
    """The same system without its jumps (`julius2009approximations`, Sec. V-A.3)."""
    s = _linear(system)
    F = s.F if s.n_brownian else np.zeros((1, s.n_x, s.n_x))
    return replace(s, F=F, G=None, jumps=(), name=f"{s.name or 'system'} without jumps")


def keep_states(system, states) -> LinearJumpDiffusion:
    """The system with only the listed state variables: the rows and columns of the others are
    removed from every matrix (`julius2009approximations`, Sec. V-A.1, removes the last two)."""
    s = _linear(system)
    k = np.arange(s.n_x)[states] if isinstance(states, slice) else np.asarray(states, dtype=int)
    if k.ndim != 1 or k.size == 0 or np.unique(k % s.n_x).size != k.size:
        raise ValueError("states must be a non-empty list of different state indices")
    ix = np.ix_(k, k)
    return LinearJumpDiffusion(
        A=s.A[ix],
        F=[f[ix] for f in s.F] if s.n_brownian else None,
        C=s.C[:, k],
        jumps=tuple(LinearJump(j.rate, j.R[ix]) for j in s.jumps),
        state_space=_whole(k.size),
        input_space=_whole(0),
        name=f"{s.name or 'system'}, {k.size} of {s.n_x} states",
    )


# ----------------------------------------------------------------------------- the function


@dataclass(frozen=True, eq=False)
class StochasticBisimulation:
    """A checked stochastic bisimulation function :math:`\\phi(x_c, x_a) = x^\\top M x`,
    :math:`x = (x_c, x_a)`, between two random systems (`julius2009approximations`, Def. 5).

    - ``condition``: the :class:`~ddma.core.DriftCondition` of :math:`\\phi` with
      :math:`c = 0`;
    - ``v0``: the largest :math:`\\phi` over the starts it was computed for; the statements
      below hold for every pair of starts with :math:`\\phi \\le` ``v0``.
    """

    concrete: Any
    abstract: Any
    condition: DriftCondition
    v0: float
    method: str = "sdp"
    form: str = field(default="quadratic", init=False)

    @property
    def M(self) -> np.ndarray:
        """The matrix :math:`M`."""
        return self.condition.V.M

    def value(self, x_c, x_a) -> float:
        """:math:`\\phi(x_c, x_a)`."""
        return self.condition.start(np.concatenate([np.ravel(x_c), np.ravel(x_a)]))

    def _v0(self, v0) -> float:
        return self.v0 if v0 is None else float(v0)

    def probability(self, level: float, v0: float | None = None) -> float:
        """A bound on the probability that the outputs are ever ``level`` or more apart
        (Thm. 3): :math:`\\phi_0 / \\varepsilon^2`, at most 1."""
        return float(self.condition.output_exceedance(self._v0(v0), float(level)))

    def level(self, probability: float, v0: float | None = None) -> float:
        """The gap that is reached with at most this probability (Cor. 6):
        :math:`\\sqrt{\\phi_0 / p}`."""
        p = float(probability)
        if not 0 < p <= 1:
            raise ValueError("the probability must lie in (0, 1]")
        return float(np.sqrt(self.condition.gain * self._v0(v0) / p))

    def risk_bound(self, abstract_risk: float, level: float, v0: float | None = None) -> float:
        """A bound on the probability that the concrete output ever enters an unsafe set, from
        ``abstract_risk``, a bound on the probability that the abstract output ever comes within
        ``level`` of it (Thm. 7): the sum of ``abstract_risk`` and :meth:`probability`."""
        r = float(abstract_risk)
        if not 0 <= r <= 1:
            raise ValueError("abstract_risk is a probability")
        return min(1.0, r + self.probability(level, v0))

    def as_abstraction(self, *, probability: float | None = None, level: float | None = None,
                       v0: float | None = None) -> Abstraction:  # fmt: skip
        """The :class:`~ddma.core.Abstraction` with the relation
        ``stochastic_simulation_function``, two-sided (the source: for systems without inputs
        the function works both ways), for the starts with :math:`\\phi \\le` ``v0``. Give the
        ``probability`` (:math:`\\delta`) or the ``level`` (:math:`\\varepsilon`); the other one
        follows."""
        if (probability is None) == (level is None):
            raise ValueError("give either the probability or the level")
        v0 = self._v0(v0)
        eps = self.level(probability, v0) if level is None else float(level)
        if not eps > 0:
            raise ValueError("the level must be > 0 (for phi = 0 at the start, choose a level)")
        delta = self.probability(eps, v0) if probability is None else float(probability)
        relation = Relation(
            "stochastic_simulation_function",
            left="concrete",
            output_match=Distance(norm="2"),
            precision=Precision(eps, delta),
            witness=LevelSetWitness(self, v0),
            two_sided=True,
        )
        gap = self.condition.largest_output(v0, eps)
        holds = Guarantee(
            RelationHolds(relation),
            assumptions=(
                Assumption(
                    "same_noise",
                    "the two systems are compared on the same Brownian motions and jump times",
                ),
            ),
            depends_on=(gap,),
            sources=(Citation(JP09, "Defs. 2 and 5, Thm. 3, Lemma 9"),),
            results=("R-0110",),
            time_scope=gap.time_scope,
        )
        a, c = _common_output_space(self.abstract, self.concrete)
        method = Method(
            "ddma.stochastic_bisimulation",
            sources=(Citation(JP09, "Sec. III-B, eqs. (39), (40)"),),
            parameters={"v0": v0, "method": self.method},
        )
        return Abstraction(c, a, relation, (holds, gap), method)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "stochastic_bisimulation_function",
            "form": self.form,
            "M": self.M.tolist(),
            "v0": float(self.v0),
            "gain": float(self.condition.gain),
        }


def _pieces(joint) -> tuple:
    """:math:`\\bar A = A + \\sum_j \\lambda_j R_j` and the matrices :math:`N_k` with
    :math:`Q(M) = M \\bar A + \\bar A^\\top M + \\sum_k N_k^\\top M N_k`."""
    drift = joint.A + sum((j.rate * j.R for j in joint.jumps), np.zeros_like(joint.A))
    parts = [f for f in joint.F if np.any(f)]
    parts += [np.sqrt(j.rate) * j.R for j in joint.jumps if j.rate > 0 and np.any(j.R)]
    return drift, parts


def _rate_matrix(M, drift, parts) -> np.ndarray:
    Q = M @ drift
    Q = Q + Q.T
    for N in parts:
        Q = Q + N.T @ M @ N
    return Q


def _decreasing(drift, parts) -> np.ndarray:
    """The :math:`P` with :math:`Q(P) = -I`. It is positive definite exactly when the average of
    :math:`\\|x\\|^2` tends to zero (mean-square stability); CertificateError otherwise."""
    n = len(drift)
    eye = np.eye(n)
    K = np.kron(drift.T, eye) + np.kron(eye, drift.T)
    for N in parts:
        K += np.kron(N.T, N.T)
    try:
        P = np.linalg.solve(K, -eye.ravel()).reshape(n, n)
    except np.linalg.LinAlgError:
        P = np.full((n, n), np.nan)
    P = 0.5 * (P + P.T)
    if not np.all(np.isfinite(P)) or np.linalg.eigvalsh(P)[0] <= 0:
        raise CertificateError(
            "the two systems together are not stable in mean square: some average of |x|^2 does "
            "not tend to zero, and ddma does not look for a function then"
        )
    return P


def _solve(drift, parts, C, starts) -> np.ndarray:
    import cvxpy as cp

    # M does not depend on the size of the starts and grows with |C|^2; the solver's tolerances are
    # partly absolute, so it gets starts and outputs of size one
    n = len(drift)
    size, gain = np.max(np.linalg.norm(starts, axis=1)), np.linalg.norm(C, 2)
    starts = starts / size if size > 0 else np.eye(n)
    gain = gain if gain > 0 else 1.0
    C = C / gain
    M = cp.Variable((n, n), symmetric=True)
    t = cp.Variable()
    Q = M @ drift + drift.T @ M + sum(N.T @ M @ N for N in parts)
    values = [cp.sum(cp.multiply(np.outer(x, x), M)) <= t for x in starts]
    problem = cp.Problem(cp.Minimize(t), [M - C.T @ C >> 0, Q << 0, *values])
    for solver in ("CLARABEL", "SCS"):
        if solver not in cp.installed_solvers():
            continue
        try:
            problem.solve(solver=solver)
        except cp.error.SolverError:
            continue
        if problem.status in ("optimal", "optimal_inaccurate") and M.value is not None:
            return 0.5 * gain**2 * (M.value + M.value.T)
    raise CertificateError(f"the semidefinite program was not solved ({problem.status})")


def stochastic_bisimulation(concrete, abstract, starts, *, M=None) -> StochasticBisimulation:
    """The quadratic stochastic bisimulation function with the smallest bound for the given
    starts (`julius2009approximations`, Sec. III-B).

    ``concrete`` and ``abstract`` are :class:`~ddma.core.LinearJumpDiffusion` records without
    inputs, or :class:`LinearHybridAutomaton` records; Brownian motions and jumps are matched by
    their number (:func:`~ddma.core.joint_system`). ``starts = (x_c, x_a)`` is one pair of
    starts, or two arrays with one pair per row. The largest :math:`\\phi` over the rows is
    minimised. :math:`\\phi` is convex, so the bound holds for every pair in the convex hull of the
    rows too.

    ``M`` given: it is only checked, with nothing repaired (ValueError when it fails).

    The solver's :math:`M` violates the two inequalities by its tolerance. ddma adds a
    small multiple of :math:`P` that repairs both, where :math:`Q(P) = -I` (R-0110, item 5), and
    then checks the sum by eigenvalues. :math:`P` exists when the two systems are stable in mean
    square; CertificateError when they are not. The semidefinite program has :math:`n^2 / 2`
    unknowns for :math:`n` joint states: about 3 seconds for 44.
    """
    a, b = _linear(concrete, "concrete"), _linear(abstract, "abstract")
    joint = joint_system(a, b)
    X = np.hstack([_starts(starts[0], a.n_x, "x_c"), _starts(starts[1], b.n_x, "x_a")])
    if M is not None:
        condition = quadratic_condition(joint, M)
        if condition.gain > 1 + 1e-9:
            raise ValueError(
                f"M - C'C is not positive semidefinite: |y|^2 <= {condition.gain:.6g} phi only"
            )
        return StochasticBisimulation(a, b, condition, _largest(condition, X), "given")
    if not sdp_available():
        raise ImportError("stochastic_bisimulation needs CVXPY with Clarabel or SCS: pip install "
                          "ddma[sdp]")  # fmt: skip
    drift, parts = _pieces(joint)
    P = _decreasing(drift, parts)
    M0 = _solve(drift, parts, joint.C, X)
    missing = max(0.0, -np.linalg.eigvalsh(M0 - joint.C.T @ joint.C)[0]) / np.linalg.eigvalsh(P)[0]
    growth = max(0.0, np.linalg.eigvalsh(_rate_matrix(M0, drift, parts))[-1])
    extra = 1.001 * (missing + growth) + 1e-9 * np.linalg.norm(M0, 2) / np.linalg.norm(P, 2)
    for _ in range(8):
        try:
            condition = quadratic_condition(joint, M0 + extra * P)
        except ValueError:  # rounding: M not definite enough, or the rate still positive
            condition = None
        if condition is not None and condition.gain <= 1 + 1e-9:
            return StochasticBisimulation(a, b, condition, _largest(condition, X))
        extra *= 10
    raise CertificateError("the solver's matrix could not be repaired: no function was found")


def _starts(x, n: int, name: str) -> np.ndarray:
    X = np.atleast_2d(np.asarray(x, dtype=float))
    if X.ndim != 2 or X.shape[1] != n or len(X) == 0 or not np.all(np.isfinite(X)):
        raise ValueError(f"the starts {name} must be finite rows of length {n}, got {X.shape}")
    return X


def _largest(condition, X) -> float:
    return float(np.max(condition.V(X)))
