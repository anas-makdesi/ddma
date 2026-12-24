"""Linear systems given by implicit equations (descriptor systems; core requirement 14, CR-3).

:class:`LinearDescriptorSystem` holds

.. math::

    M x^+ = A x + B u + E w \\quad\\text{(discrete time)}, \\qquad
    M \\dot x = A x + B u + E w \\quad\\text{(continuous time)}, \\qquad y = C x + D u,

with :math:`q` equations in :math:`n_x` unknowns: :math:`M` and :math:`A` are
:math:`q \\times n_x` and :math:`M` may be singular or not square. A zero row of :math:`M` is
an algebraic equation, such as Kirchhoff's current law in a circuit. The source writes the
same system as :math:`E \\dot x = A x + B u + G d` (Megawati and van der Schaft 2018, eq. (1),
``megawati2018bisimulation``); ddma keeps :math:`E` for the disturbance matrix (Concepts,
Notation) and writes :math:`M` for the matrix on the left.

The record carries its **consistent subspace** :math:`\\mathcal{V}^*`: the largest subspace
:math:`\\mathcal{V}` with

.. math::

    A \\mathcal{V} \\subseteq M \\mathcal{V} + \\operatorname{im} E, \\qquad
    \\operatorname{im} B \\subseteq M \\mathcal{V} + \\operatorname{im} E,

or *empty* when no subspace satisfies both (Megawati and van der Schaft 2018, Sec. 2,
eq. (2)). In continuous time these are the initial states from which, for every input,
some disturbance and a solution exist (same place; their Thm. 1 and Cor. 1 give the
solutions). In discrete time they are exactly the states from which the system is never
stuck, whatever the inputs, when the disturbance and the next state are chosen step by step
from the inputs so far [elementary, proof on the guide page *Implicit equations*]. Inputs
and disturbances range over all of :math:`\\mathbb{R}^{n_u}` and :math:`\\mathbb{R}^{n_w}`
here, as in the source. A bounded disturbance set can shrink the set of states that are
never stuck (it stays inside :math:`\\mathcal{V}^*`); a bounded input set whose affine hull is
all of :math:`\\mathbb{R}^{n_u}` leaves it equal to :math:`\\mathcal{V}^*`, and a smaller input
set can enlarge it beyond :math:`\\mathcal{V}^*` [elementary, guide page].

What the record offers:

* :meth:`~LinearDescriptorSystem.consistent_basis`, :meth:`~LinearDescriptorSystem.consistent_set`,
  :meth:`~LinearDescriptorSystem.is_consistent`;
* :meth:`~LinearDescriptorSystem.moves`: the successors (discrete time) or consistent
  velocities (continuous time) :math:`\\{f \\in \\mathcal{V}^* : M f = A x + B u + E w\\}`,
  an affine set (Megawati and van der Schaft 2018, Cor. 1, eq. (20), in continuous time);
* :meth:`~LinearDescriptorSystem.step` and :meth:`~LinearDescriptorSystem.simulate` in
  discrete time when that set is one point;
* :meth:`~LinearDescriptorSystem.as_linear_system`: the ordinary system on
  :math:`\\mathcal{V}^*` when it exists (always when :math:`M` is square and invertible);
* :meth:`~LinearDescriptorSystem.is_regular` and
  :meth:`~LinearDescriptorSystem.transfer_matrix` (their Def. 3 and Thm. 4).

Methods refuse implicit systems unless their :class:`~ddma.core.Scope` says
``equations="any"``, because a method that reads ``A`` and ``B`` as :math:`x^+ = A x + B u`
would misread them. Nonlinear implicit equations :math:`0 = F(x^+, x, u, w)` are left for a
later record (Anas, 14 Dec 2026: linear first, in both time domains).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .sets import Box, EmptySet
from .statespace import (
    LinearSystem,
    _batch,
    _FeedthroughOutput,
    _LinearOutput,
    _matrix,
    _PointSystem,
)
from .systems import identity_output
from .timedomain import ContinuousTime, DiscreteTime

__all__ = ["LinearDescriptorSystem", "consistent_subspace"]

#: relative tolerance of the rank decisions (singular values below RTOL times the largest
#: matrix norm count as zero)
RTOL = 1e-10


def _unit(X: np.ndarray) -> np.ndarray:
    """``X`` divided by its spectral norm (unchanged when zero or empty)."""
    if X.size == 0:
        return X
    nrm = np.linalg.norm(X, 2)
    return X / nrm if nrm > 0 else X


def _orth(X: np.ndarray, tol: float) -> np.ndarray:
    """Orthonormal basis (columns) of the column space of ``X``."""
    if X.size == 0:
        return np.zeros((X.shape[0], 0))
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, s > tol]


def _null(X: np.ndarray, tol: float) -> np.ndarray:
    """Orthonormal basis (columns) of the null space of ``X``."""
    n = X.shape[1]
    if X.shape[0] == 0:
        return np.eye(n)
    _, s, Vt = np.linalg.svd(X, full_matrices=True)
    r = int(np.sum(s > tol))
    return Vt[r:].T.copy()


def _residual(S: np.ndarray, X: np.ndarray) -> np.ndarray:
    """``X`` minus its orthogonal projection onto the span of the orthonormal ``S``."""
    return X - S @ (S.T @ X) if S.shape[1] else X


def consistent_subspace(M, A, B=None, E=None, *, rtol: float = RTOL):
    """Orthonormal basis of the consistent subspace :math:`\\mathcal{V}^*` of
    :math:`M \\dot x = A x + B u + E w` (or :math:`M x^+ = \\dots`), or ``None`` when it is
    empty.

    :math:`\\mathcal{V}^*` is the largest subspace :math:`\\mathcal{V}` with
    :math:`A \\mathcal{V} \\subseteq M \\mathcal{V} + \\operatorname{im} E` and
    :math:`\\operatorname{im} B \\subseteq M \\mathcal{V} + \\operatorname{im} E`
    (Megawati and van der Schaft 2018, eq. (2)). It is computed by the recursion

    .. math::

        \\mathcal{V}_0 = \\mathbb{R}^{n_x}, \\qquad
        \\mathcal{V}_{j+1} = \\mathcal{V}_j \\cap A^{-1}(M \\mathcal{V}_j + \\operatorname{im} E),

    which stops after at most :math:`n_x` strict steps at the largest subspace satisfying the
    first condition; then the second condition holds for it or for no subspace at all. With
    :math:`E = 0` this is the Wong sequence (Berger and Trenn 2012, Def. 2.1 and eq. (2.1),
    ``berger2012quasi``); the version with :math:`\\operatorname{im} E` and the two claims
    are [elementary] (proof on the guide page *Implicit equations*).

    Returns an :math:`n_x \\times r` array with orthonormal columns (:math:`r = 0` for the
    subspace :math:`\\{0\\}`), the identity when :math:`\\mathcal{V}^* = \\mathbb{R}^{n_x}`,
    or ``None``. Each of :math:`M, A, B, E` is first divided by its own norm (the conditions
    do not change), and singular values below ``rtol`` then count as zero (floating point;
    not exact arithmetic).
    """
    M = np.atleast_2d(np.asarray(M, float))
    A = np.atleast_2d(np.asarray(A, float))
    q, n = A.shape
    if M.shape != (q, n):
        raise ValueError(f"M must have the shape of A {(q, n)}, got {M.shape}")
    B = np.zeros((q, 0)) if B is None else np.asarray(B, float).reshape(q, -1)
    E = np.zeros((q, 0)) if E is None else np.asarray(E, float).reshape(q, -1)
    # both conditions keep their meaning when each matrix is multiplied by its own nonzero
    # number, so each is scaled to norm 1 before the rank decisions (a capacitance of 1e-12
    # next to a resistance of 50 is not mistaken for zero)
    M, A, B, E = (_unit(X) for X in (M, A, B, E))
    tol = rtol
    V = np.eye(n)
    for _ in range(n + 1):
        S = _orth(np.hstack([M @ V, E]), tol)  # basis of M V + im E
        P = _null(_residual(S, A @ V), tol)  # coordinates z in V with A V z in M V + im E
        if P.shape[1] == V.shape[1]:
            break
        V = _orth(V @ P, tol)
    S = _orth(np.hstack([M @ V, E]), tol)
    if B.shape[1] and np.linalg.norm(_residual(S, B)) > tol:
        return None
    return np.eye(n) if V.shape[1] == n else V


class _ThroughBasis:
    """The output map :math:`z \\mapsto H(V z)` of :meth:`LinearDescriptorSystem.as_linear_system`
    (module level, so the record pickles)."""

    __name__ = "output_through_basis"

    def __init__(self, H, V):
        self.H, self.V = H, V

    def __call__(self, z):
        return self.H(np.asarray(z, dtype=float) @ self.V.T)


def _space_in(space, V: np.ndarray):
    """The set :math:`\\{z : V z \\in X\\}` for a Box ``space`` (exact; infinite bounds
    dropped), as a Box when V is the identity, else a Polytope."""
    from .polytope import Polytope

    n, r = V.shape
    if r == n and np.array_equal(V, np.eye(n)):
        return space
    if not isinstance(space, Box):
        raise TypeError("as_linear_system needs a Box state space (or M invertible)")
    lo, hi = np.asarray(space.lo, float), np.asarray(space.hi, float)
    rows, rhs = [], []
    for j in range(n):
        if np.isfinite(hi[j]):
            rows.append(V[j]), rhs.append(hi[j])
        if np.isfinite(lo[j]):
            rows.append(-V[j]), rhs.append(-lo[j])
    if not rows:
        return Box(np.full(r, -np.inf), np.full(r, np.inf))
    return Polytope(np.array(rows), np.array(rhs))


@dataclass(frozen=True, eq=False)
class LinearDescriptorSystem(_PointSystem):
    """:math:`M x^+ = A x + B u + E w` (discrete time) or :math:`M \\dot x = A x + B u + E w`
    (continuous time), output :math:`y = C x + D u`; :math:`M` may be singular or not square
    (Megawati and van der Schaft 2018, eq. (1), there :math:`E \\dot x = A x + B u + G d`).

    ``M`` and ``A`` are :math:`q \\times n_x` (:math:`q` equations), ``B`` is
    :math:`q \\times n_u` and ``E`` (default: no disturbance) :math:`q \\times n_w`. ``C``
    defaults to the identity and ``D`` to zero; when :math:`C = I`, :math:`D = 0` the outputs
    are the states. The state space and the other sets are as in
    :class:`~ddma.core.LinearSystem`. Equality and hashing are by identity.

    The consistent subspace :math:`\\mathcal{V}^*` is computed once, on first use
    (:meth:`consistent_basis`). ``rtol`` sets the rank decisions of that computation.

    Capabilities: :class:`~ddma.core.PointDynamics` in discrete time when every move is
    unique (:meth:`has_unique_moves`); none otherwise. Methods accept the record only when
    their scope says ``equations="any"`` (the attribute ``implicit`` is True).
    """

    M: Any = None
    A: Any = None
    B: Any = None
    state_space: Any = None
    input_space: Any = None
    E: Any = None
    C: Any = None
    D: Any = None
    disturbance: Any = None
    n_w: int | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()
    rtol: float = RTOL

    #: marks a system given by implicit equations (read by :class:`~ddma.core.Scope`)
    implicit = True
    #: the fields that give the dynamics and outputs; :func:`~ddma.core.compose` compares them
    matrix_names = ("M", "A", "B", "E", "C", "D")

    def __post_init__(self):
        if self.M is None or self.A is None:
            raise ValueError("give M and A (the equations M x+ = A x + B u + E w)")
        A = _matrix(self.A, None, "A")
        q, n = A.shape
        M = _matrix(self.M, q, "M")
        if M.shape != (q, n):
            raise ValueError(f"M must have the shape of A {(q, n)}, got {M.shape}")
        B = _matrix(np.zeros((q, 0)) if self.B is None else self.B, q, "B")
        E = _matrix(np.zeros((q, 0)) if self.E is None else self.E, q, "E")
        C = _matrix(np.eye(n) if self.C is None else self.C, None, "C")
        if C.shape[1] != n:
            raise ValueError(f"C must have {n} columns, got shape {C.shape}")
        D = _matrix(np.zeros((C.shape[0], B.shape[1])) if self.D is None else self.D, None, "D")
        if D.shape != (C.shape[0], B.shape[1]):
            raise ValueError(f"D must have shape {(C.shape[0], B.shape[1])}, got {D.shape}")
        for k, v in (("M", M), ("A", A), ("B", B), ("E", E), ("C", C), ("D", D)):
            object.__setattr__(self, k, v)
        if not isinstance(self.time, (DiscreteTime, ContinuousTime)):
            raise TypeError("time must be DiscreteTime or ContinuousTime")
        if self.disturbance is not None and E.shape[1] == 0:
            raise ValueError("a disturbance is given but E has no columns: give E")
        if self.n_w is None:
            object.__setattr__(self, "n_w", E.shape[1])
        identity_out = C.shape == (n, n) and np.array_equal(C, np.eye(n)) and not np.any(D)
        # a map built here before (dataclasses.replace passes it back in) is rebuilt from the
        # current C and D, as in LinearSystem
        built = isinstance(self.output_map, (_LinearOutput, _FeedthroughOutput))
        if built or self.output_map is identity_output:
            object.__setattr__(self, "output_map", None)
            if self.output_space is self.state_space and not identity_out:
                object.__setattr__(self, "output_space", None)
        if self.output_map is None and not identity_out:
            out = _FeedthroughOutput() if np.any(D) else _LinearOutput(C)
            object.__setattr__(self, "output_map", out)
        object.__setattr__(self, "_linear_out", not identity_out)
        given_y = self.output_space
        super().__post_init__()
        if given_y is None and not identity_out:
            object.__setattr__(self, "output_space", None)
        dims = {"n_x": (n, self.n_x), "n_u": (B.shape[1], self.n_u), "n_w": (E.shape[1], self.n_w)}
        for name, (want, got) in dims.items():
            if want != got:
                raise ValueError(f"{name}: the matrices give {want}, the sets give {got}")
        object.__setattr__(self, "_V", False)  # not computed yet

    # ------------------------------------------------------------------ basics
    @property
    def n_eq(self) -> int:
        """Number of equations :math:`q` (rows of :math:`M` and :math:`A`)."""
        return self.A.shape[0]

    @property
    def is_discrete_time(self) -> bool:
        """True when the time domain is discrete."""
        return isinstance(self.time, DiscreteTime)

    def output(self, x, u=None):
        """:math:`y = C x + D u` (``u`` required when :math:`D \\neq 0`), or the given
        output map."""
        if not self._linear_out:
            return self.output_map(x)
        if not isinstance(self.output_map, (_LinearOutput, _FeedthroughOutput)):
            return self.output_map(x)
        y = np.asarray(x, dtype=float) @ self.C.T
        if np.any(self.D):
            if u is None:
                raise TypeError("the output depends on the input (D != 0): give u")
            y = y + np.asarray(u, dtype=float) @ self.D.T
        return y

    def _tol(self) -> float:
        """Tolerance for orthonormal bases (unit-norm matrices)."""
        return self.rtol

    # ------------------------------------------------------------------ consistency
    def consistent_basis(self) -> np.ndarray | None:
        """Orthonormal basis :math:`V` (:math:`n_x \\times r`) of the consistent subspace
        :math:`\\mathcal{V}^* = \\operatorname{im} V`, the identity when every state is
        consistent, or ``None`` when :math:`\\mathcal{V}^*` is empty (no subspace satisfies
        the two conditions; :func:`consistent_subspace`)."""
        if self._V is False:
            V = consistent_subspace(self.M, self.A, self.B, self.E, rtol=self.rtol)
            object.__setattr__(self, "_V", V)
        return self._V

    def consistent_set(self):
        """:math:`\\mathcal{V}^*` as a set: an :class:`~ddma.core.EmptySet` when empty, a
        :class:`~ddma.core.Box` of all of :math:`\\mathbb{R}^{n_x}` when every state is
        consistent, else a :class:`~ddma.core.Polytope` given by equality rows only
        (unbounded). Intersect it with the state space for the consistent states in
        :math:`X`."""
        from .polytope import Polytope

        V = self.consistent_basis()
        n = self.n_x
        if V is None:
            return EmptySet(n)
        if V.shape[1] == n:
            return Box(np.full(n, -np.inf), np.full(n, np.inf))
        N = _null(V.T, self._tol()) if V.shape[1] else np.eye(n)  # basis of V*'s complement
        return Polytope(np.zeros((0, n)), np.zeros(0), N.T, np.zeros(N.shape[1]))

    def is_consistent(self, x, tol: float | None = None):
        """True where the state ``x`` (one point or rows) lies in :math:`\\mathcal{V}^*`
        (distance at most ``tol``, default ``rtol`` times the norm of ``x``, at least
        ``rtol``)."""
        X = np.atleast_2d(np.asarray(x, float))
        V = self.consistent_basis()
        if V is None:
            out = np.zeros(X.shape[0], bool)
        else:
            d = np.linalg.norm(X - (X @ V) @ V.T, axis=1)
            t = self.rtol * np.maximum(1.0, np.linalg.norm(X, axis=1)) if tol is None else tol
            out = d <= t
        return bool(out[0]) if np.ndim(x) <= 1 else out

    def has_unique_moves(self) -> bool:
        """True when :math:`\\mathcal{V}^*` is non-empty and meets :math:`\\ker M` only in 0,
        so that :meth:`moves` is at most one point [elementary: two moves differ by a
        vector of :math:`\\mathcal{V}^* \\cap \\ker M`]."""
        V = self.consistent_basis()
        if V is None:
            return False
        if V.shape[1] == 0:
            return True
        return _null(_unit(self.M) @ V, self.rtol).shape[1] == 0

    def capabilities(self) -> tuple:
        """Point dynamics in discrete time when moves are unique and every disturbance value
        admits one (then :meth:`step` is defined at every consistent state, i.e. on
        :math:`\\mathcal{V}^* \\cap X`, not on states outside :math:`\\mathcal{V}^*`), else
        nothing (the record is a system signature with implicit equations)."""
        from .dynamics import PointDynamics

        if self.is_discrete_time and self.has_unique_moves() and self._free_disturbance():
            return (PointDynamics,)
        return ()

    def _free_disturbance(self) -> bool:
        """True when every disturbance value admits a move from every consistent state:
        :math:`\\operatorname{im} E \\subseteq M \\mathcal{V}^*` [elementary: by (i) and (ii)
        the rest of the right-hand side already lies in :math:`M \\mathcal{V}^*` when moves
        are unique and the disturbance part is free]."""
        V = self.consistent_basis()
        if V is None:
            return False
        if self.E.size == 0:
            return True
        S = _orth(_unit(self.M) @ V, self.rtol)
        return bool(np.linalg.norm(_residual(S, _unit(self.E))) <= self.rtol * 10)

    # ------------------------------------------------------------------ moves
    def _move(self, x, u, w):
        """(particular solution, direction basis) of :meth:`moves` for one point, or None."""
        V = self.consistent_basis()
        if V is None:
            raise ValueError("the consistent subspace is empty: the system has no runs")
        X, U, W, _ = _batch(self, x, u, w)
        if X.shape[0] != 1:
            raise ValueError("moves takes one state (a 1-D array), not rows")
        if not self.is_consistent(X[0]):
            raise ValueError("x is not a consistent state (not in the consistent subspace)")
        terms = (X[0] @ self.A.T, U[0] @ self.B.T, W[0] @ self.E.T)
        r = sum(terms)
        size = sum(np.linalg.norm(t) for t in terms)  # scale of the right-hand side
        MV = self.M @ V
        if V.shape[1] == 0:
            ok = np.linalg.norm(r) <= self.rtol * size
            return (np.zeros(self.n_x), np.zeros((self.n_x, 0))) if ok else None
        z, *_ = np.linalg.lstsq(MV, r, rcond=None)
        scale = size + np.linalg.norm(MV, 2) * np.linalg.norm(z)
        if np.linalg.norm(MV @ z - r) > self.rtol * max(scale, np.finfo(float).tiny):
            return None
        K = _null(_unit(MV), self.rtol)
        return V @ z, V @ K

    def moves(self, x, u, w=None):
        """The set :math:`\\{f \\in \\mathcal{V}^* : M f = A x + B u + E w\\}` for a
        consistent state ``x``: the successors in discrete time, the consistent velocities
        :math:`\\dot x` in continuous time, at time 0 for inputs and disturbances
        continuous at 0 (Megawati and van der Schaft 2018, Thm. 1, Cor. 1, eq. (20)). ``x`` is
        one state (a 1-D array).

        Returns an :class:`~ddma.core.EmptySet` when this disturbance value admits no move
        (in the source the disturbance is chosen by the system, so some value always works:
        :math:`A x + B u \\in M \\mathcal{V}^* + \\operatorname{im} E` by (i) and (ii)
        [elementary]), a one-point
        :class:`~ddma.core.Box` when the move is unique, else a
        :class:`~ddma.core.Polytope` of equality rows (an affine set). ``w`` defaults to 0.
        Raises ``ValueError`` for an inconsistent ``x``.
        """
        from .polytope import Polytope

        out = self._move(x, u, w)
        n = self.n_x
        if out is None:
            return EmptySet(n)
        p, K = out
        if K.shape[1] == 0:
            return Box(p, p)
        N = _null(K.T, self._tol())
        return Polytope(np.zeros((0, n)), np.zeros(0), N.T, N.T @ p)

    def step(self, x, u, w=None) -> np.ndarray:
        """The unique successor (discrete time; :meth:`has_unique_moves` must hold) of a
        consistent state, for one point or rows. Raises ``ValueError`` when ``x`` is not
        consistent or this disturbance value admits no successor."""
        if not self.is_discrete_time:
            raise TypeError("step is for discrete time; use moves for the velocities")
        if not self.has_unique_moves():
            raise ValueError("successors are not unique (or there are none): use moves")
        X, U, W, single = _batch(self, x, u, w)
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            m = self._move(X[i], U[i], W[i])
            if m is None:
                raise ValueError(f"no successor for row {i}: this disturbance value has none")
            out[i] = m[0]
        return out[0] if single else out

    def simulate(self, x0, inputs, disturbances=None) -> np.ndarray:
        """Trajectory :math:`x_0, \\dots, x_N` under the input rows ``inputs`` (discrete time,
        unique successors; :meth:`step`)."""
        U = np.asarray(inputs, float)
        N = U.shape[0] if U.ndim >= 1 else 1
        U = U.reshape(N, self.n_u)
        W = (
            np.zeros((N, self.n_w))
            if disturbances is None
            else np.asarray(disturbances, float).reshape(N, self.n_w)
        )
        traj = [np.asarray(x0, float).reshape(self.n_x)]
        for k in range(N):
            traj.append(self.step(traj[-1], U[k], W[k]))
        return np.array(traj)

    # ------------------------------------------------------------------ explicit form
    def as_linear_system(self, name: str | None = None) -> LinearSystem:
        """The ordinary system on the consistent subspace, :math:`z^+ = \\hat A z + \\hat B u
        + \\hat E w` (or :math:`\\dot z = \\dots`), with :math:`x = V z`
        (:meth:`consistent_basis`), :math:`\\hat A = (MV)^+ A V`, :math:`\\hat B = (MV)^+ B`,
        :math:`\\hat E = (MV)^+ E` and output :math:`y = C V z + D u`.

        Exists when moves are unique (:meth:`has_unique_moves`) and every disturbance value
        admits a move (:math:`\\operatorname{im} E \\subseteq M \\mathcal{V}^*`); then for
        every consistent :math:`x = V z`, input and disturbance the unique move is
        :math:`V(\\hat A z + \\hat B u + \\hat E w)` [elementary: :math:`MV` has full column
        rank and :math:`A V z + B u + E w \\in M \\mathcal{V}^*`]. When :math:`M` is square
        and invertible, :math:`V = I`, so this is :math:`x^+ = M^{-1}(A x + B u + E w)` in the
        same coordinates. Otherwise the state space must be a Box; the new state space is
        :math:`\\{z : V z \\in X\\}` (a Polytope) and the initial set is the same preimage
        when it was the state space.
        """
        V = self.consistent_basis()
        if V is None:
            raise ValueError("the consistent subspace is empty: no ordinary system exists")
        if V.shape[1] == 0:
            raise ValueError("the consistent subspace is {0}: no ordinary system exists")
        if not self.has_unique_moves():
            raise ValueError("moves are not unique (V* meets ker M): no ordinary system")
        MV = self.M @ V
        if not self._free_disturbance():
            raise ValueError(
                "some disturbance values admit no move (im E is not inside M V*): "
                "no ordinary system with a free disturbance"
            )
        P = np.linalg.pinv(MV)
        X = _space_in(self.state_space, V)
        X0 = X if self.initial is self.state_space else _space_in(self.initial, V)
        identity = V.shape[1] == self.n_x and np.array_equal(V, np.eye(self.n_x))
        own_map = not isinstance(self.output_map, (_LinearOutput, _FeedthroughOutput)) and (
            self.output_map is not identity_output
        )
        keep_out = identity and not self._linear_out
        extra = {}
        if own_map:
            # the user's H(x), read at x = V z
            extra["output_map"] = self.output_map if identity else _ThroughBasis(self.output_map, V)
            extra["output_space"] = self.output_space
        sys = LinearSystem(
            A=P @ self.A @ V,
            B=P @ self.B,
            state_space=X,
            input_space=self.input_space,
            E=P @ self.E if self.n_w else None,
            C=None if (keep_out or own_map) else self.C @ V,
            D=None if (keep_out or own_map) else self.D,
            disturbance=self.disturbance,
            n_w=self.n_w,
            **({} if own_map else {"output_space": self.output_space}),
            initial=X0,
            time=self.time,
            measurement_noise=self.measurement_noise,
            name=self.name if name is None else name,
            **extra,
            state_names=self.state_names if identity else (),
            input_names=self.input_names,
            disturbance_names=self.disturbance_names,
        )
        return sys

    # ------------------------------------------------------------------ pencil
    def is_regular(self) -> bool:
        """True when :math:`M` is square and :math:`\\det(sM - A)` is not the zero
        polynomial (a regular pencil, Megawati and van der Schaft 2018, Def. 3).

        The determinant has degree at most :math:`n_x`, so it is not identically zero iff
        it is nonzero at one of :math:`n_x + 1` distinct points [elementary]; the test uses
        points on a circle and a numerical rank."""
        if self.M.shape[0] != self.M.shape[1]:
            return False
        n = self.n_x
        M, A = _unit(self.M), _unit(self.A)  # det(s aM - bA) vanishes identically iff det(sM - A)
        for k in range(n + 1):
            s = 2.0 * np.exp(2j * np.pi * (k + 0.37) / (n + 1))
            P = s * M - A
            sv = np.linalg.svd(P, compute_uv=False)
            if sv[-1] > self.rtol * max(1.0, sv[0]):
                return True
        return False

    def transfer_matrix(self, s) -> np.ndarray:
        """:math:`C (sM - A)^{-1} B + D` at the complex number ``s`` (regular pencils only,
        and ``s`` not a root of :math:`\\det(sM - A)`). Megawati and van der Schaft 2018,
        Thm. 4, use :math:`C (sE - A)^{-1} B` (no :math:`D`); the term :math:`D` is ddma's
        output equation."""
        if not self.is_regular():
            raise ValueError("the transfer matrix needs a regular pencil (is_regular)")
        P = complex(s) * self.M - self.A
        return self.C @ np.linalg.solve(P, self.B.astype(complex)) + self.D

    # ------------------------------------------------------------------ data
    def to_dict(self) -> dict:
        """Plain-data form: the signature, the matrices and ``implicit``."""
        out = super().to_dict()
        for k in ("M", "A", "B", "E", "C", "D"):
            out[k] = np.asarray(getattr(self, k)).tolist()
        out["implicit"] = True
        return out
