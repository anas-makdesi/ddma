"""Bisimulation and simulation relations between continuous-time linear systems, ordinary
(van der Schaft 2004) or descriptor / differential-algebraic (Megawati and van der Schaft
2018), given as linear subspaces, and reduction by bisimulation (ordinary systems).

Sources: `vanderschaft2004equivalence` (IEEE TAC 49(12), 2004), read in full on 2026-12-21
from the open copy in the University of Groningen repository (the author's 24-page
version marked "to appear"; theorem and equation numbers below are those of that copy):
Defs. 2.1, 2.5, 5.1, Thm. 2.10, Algorithm 3.3, Thm. 3.4, Cor. 3.5, Sec. 4 (Thm. 4.2,
Prop. 4.3), Prop. 5.2, eq. (44), Prop. 5.4, eqs. (45)-(49), Sec. 6. Descriptor systems:
`megawati2018bisimulation` (IJC 91(1), 2018; arXiv 1512.04689v3, read in full on
2026-12-21), whose results reduce to the 2004 ones when the descriptor matrices are the
identity (their Remark 5). Theory register: R-0086 (ordinary systems), R-0087 (descriptor
systems).

**Systems** (ddma's notation; the sources write :math:`G_i d_i` for :math:`E_i w_i`):

.. math::

    \\Sigma_i:\\quad \\dot x_i = A_i x_i + B_i u + E_i w_i, \\qquad y_i = C_i x_i,
    \\qquad i = 1, 2,

with a common input :math:`u \\in \\mathbb{R}^{n_u}` and output space, and the disturbances
:math:`w_i` free (they model the non-determinism of each system). Inputs and disturbances are
unconstrained: the input and disturbance sets of the given :class:`ddma.core.LinearSystem`
records are not used.

**Bisimulation relation** (`vanderschaft2004equivalence`, Def. 2.1): a subspace
:math:`\\mathcal{R} \\subseteq \\mathbb{R}^{n_1} \\times \\mathbb{R}^{n_2}` such that from every
pair in :math:`\\mathcal{R}`, for every common input function, every trajectory of one
system (for some disturbance function) is matched by a trajectory of the other (for some
disturbance function) with the pair staying in :math:`\\mathcal{R}`, and :math:`C_1 x_1 = C_2
x_2` on :math:`\\mathcal{R}`. With :math:`\\mathcal{E} = \\operatorname{im} E_1 \\times
\\operatorname{im} E_2`, :math:`\\mathcal{R}` is one iff (Thm. 2.10, eq. (14); in
`megawati2018bisimulation`, eq. (37)):

- (a) :math:`\\mathcal{R} + (\\operatorname{im} E_1 \\times 0) = \\mathcal{R} + (0 \\times
  \\operatorname{im} E_2)`;
- (b) :math:`\\operatorname{diag}(A_1, A_2) \\mathcal{R} \\subseteq \\mathcal{R} + \\mathcal{E}`;
- (c) :math:`\\operatorname{im} [B_1; B_2] \\subseteq \\mathcal{R} + \\mathcal{E}`;
- (d) :math:`\\mathcal{R} \\subseteq \\ker [C_1, -C_2]`.

A **simulation relation** of :math:`\\Sigma_1` by :math:`\\Sigma_2` (Def. 5.1, Prop. 5.2) has (a)
replaced by :math:`\\mathcal{R} + (\\operatorname{im} E_1 \\times 0) \\subseteq \\mathcal{R} +
(0 \\times \\operatorname{im} E_2)` (under it, :math:`\\mathcal{R} + \\mathcal{E} = \\mathcal{R}
+ (0 \\times \\operatorname{im} E_2)`, the space used in (b), (c) of Prop. 5.2). The systems
are **bisimilar** (Def. 2.5) when some bisimulation
relation projects onto all of :math:`\\mathbb{R}^{n_1}` and of :math:`\\mathbb{R}^{n_2}`;
:math:`\\Sigma_1` **is simulated** by :math:`\\Sigma_2` when some simulation relation projects
onto all of :math:`\\mathbb{R}^{n_1}`.

**Largest relation** (:func:`maximal_bisimulation`, :func:`maximal_simulation`; Algorithm
3.3, Thm. 3.4, eq. (44)). The subspace recursion

.. math::

    \\mathcal{R}^0 = \\mathbb{R}^{n_1 + n_2}, \\qquad
    \\mathcal{R}^{j+1} = \\{z \\in \\mathcal{R}^j \\cap \\ker[C_1, -C_2] :
    \\operatorname{diag}(A_1, A_2) z \\in \\mathcal{R}^j + \\mathcal{E}\\}

stops after at most :math:`n_1 + n_2 + 1` steps at the largest subspace :math:`\\mathcal{R}^*`
with (b) and (d). The sources check (a) at every step; ddma checks it once on
:math:`\\mathcal{R}^*`, which gives the same answer [elementary, R-0086 step 1]: (a) holds for a
subspace iff its intersection with :math:`\\operatorname{im} E_1 \\times \\operatorname{im}
E_2` projects onto both :math:`\\operatorname{im} E_1` and :math:`\\operatorname{im} E_2`, a
property that passes from a subspace to every larger one. So if :math:`\\mathcal{R}^*` fails
(a), no subspace satisfies (a), (b), (d); otherwise :math:`\\mathcal{R}^*` is the largest one.
If it also satisfies (c) it is the largest bisimulation relation; otherwise there is none (the
text after Thm. 3.4). The same holds for simulation with the one-sided (a).

**Abstraction by a linear map** (:func:`projected_abstraction`): for a surjective :math:`H`
with :math:`\\ker H \\subseteq \\ker C`, the system on :math:`z = Hx`

.. math::

    \\dot z = H A H^+ z + H B u + [H E,\\; H A K]\\, \\bar w, \\qquad y = C H^+ z

(:math:`K` a basis of :math:`\\ker H`, :math:`H^+` the Moore-Penrose pseudo-inverse) simulates
:math:`\\Sigma` with the relation :math:`\\{(x, Hx)\\}`: `vanderschaft2004equivalence`,
eqs. (45)-(49) (there :math:`\\bar C` with :math:`C = \\bar C H`, which is :math:`C H^+`) and
the text after them (credited there to `pappas2003bisimilar`, Automatica 39(12), 2003, with
:math:`B = 0`; not read here); the graph is a
bisimulation relation iff :math:`\\ker H` is controlled invariant, :math:`A \\ker H
\\subseteq \\ker H + \\operatorname{im} E` (same place, via Thm. 4.2).

**Reduction by bisimulation** (:func:`bisimulation_reduction`; Sec. 4, Thm. 4.2, Prop.
4.3): a subspace :math:`\\bar{\\mathcal{R}}` with :math:`A \\bar{\\mathcal{R}} \\subseteq
\\bar{\\mathcal{R}} + \\operatorname{im} E` and :math:`\\bar{\\mathcal{R}} \\subseteq \\ker C`
(eq. (29)) is factored out: with :math:`(A + EK)\\bar{\\mathcal{R}} \\subseteq
\\bar{\\mathcal{R}}` and :math:`\\Pi` the projection onto the quotient (here: onto
:math:`\\bar{\\mathcal{R}}^\\perp`, orthonormal coordinates), :math:`\\Sigma_R: \\dot x_R =
A_R x_R + \\Pi B u + \\Pi E w`, :math:`y = C_R x_R` with :math:`A_R \\Pi = \\Pi (A + EK)`,
:math:`C_R \\Pi = C` (eqs. (30)-(35)) is bisimilar to :math:`\\Sigma` through
:math:`\\{(x, \\Pi x)\\}` (eq. (36)). The default :math:`\\bar{\\mathcal{R}}^*` (from the largest
bisimulation of :math:`\\Sigma` with itself; the largest controlled invariant subspace in
:math:`\\ker C`) gives the smallest system bisimilar to :math:`\\Sigma` by reduction.

**Descriptor (DAE) systems** (`megawati2018bisimulation` in full; roadmap M5.11). The same
functions accept :class:`ddma.core.LinearDescriptorSystem` records in continuous time,
:math:`M_i \\dot x_i = A_i x_i + B_i u + E_i w_i`, :math:`y_i = C_i x_i` (:math:`M_i`, :math:`A_i`
of size :math:`q_i \\times n_i`; the source writes :math:`E_i \\dot x_i = \\dots + G_i d_i`),
alone or paired with an ordinary system. With :math:`\\mathcal{V}_i^*` the consistent
subspaces (:func:`ddma.core.consistent_subspace`, eq. (2)), :math:`\\mathcal{G}_i =
M_i^{-1}(\\operatorname{im} E_i) \\cap \\mathcal{V}_i^*` and :math:`M_\\times =
\\operatorname{diag}(M_1, M_2)`, Thm. 2 (eq. (30)) replaces (a)-(c) by

- (a) :math:`\\mathcal{R} + (\\mathcal{G}_1 \\times 0) = \\mathcal{R} + (0 \\times
  \\mathcal{G}_2)`;
- (b) :math:`A_\\times \\mathcal{R} \\subseteq M_\\times \\mathcal{R} + \\mathcal{E}`;
- (c) :math:`\\operatorname{im} B_\\times \\subseteq M_\\times \\mathcal{R} + \\mathcal{E}`,

with :math:`\\mathcal{E} = \\operatorname{im} E_1 \\times \\operatorname{im} E_2` in the
space of the :math:`q_1 + q_2` equations; the recursion becomes :math:`A_\\times z \\in
M_\\times \\mathcal{R}^j + \\mathcal{E}` (Algorithm 1). No relation exists when a consistent
subspace is empty (Def. 1 asks :math:`\\pi_i(\\mathcal{R}) \\subseteq \\mathcal{V}_i^*`;
Example 1). Bisimilar and "simulated by" compare the projections with
:math:`\\mathcal{V}_i^*` (Def. 2, Def. 4). The abstraction on :math:`z = Hx` is the source's
descriptor form (eq. (63)) with the graph restricted to :math:`\\mathcal{V}^*` [elementary,
R-0087 step 2: the unrestricted graph, as Sec. 5 states it, fails (b) when
:math:`\\mathcal{V}^* \\ne \\mathbb{R}^n`].

Rank decisions are made in floating point on matrices scaled to norm 1 (singular values
below ``rtol`` count as zero in the recursion, residual norms below ``1e3 * rtol`` in the
membership checks), not in exact arithmetic. Systems whose stacked matrices have nonzero
entries below ``1e3 * rtol`` of their norm are refused (time scales too far apart for these
decisions). Round-off counts too (for example the structural zeros of :math:`T A T^{-1}`
computed in floating point): size alone cannot tell round-off from a real small gain, so
the caller sets known zeros to zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Citation, Guarantee
from ..core.guarantee.guarantees import Assumption
from ..core.system.descriptor import (
    LinearDescriptorSystem,
    _LinearOutput,
    _null,
    _orth,
    _residual,
    _unit,
    consistent_subspace,
)
from ..core.system.statespace import LinearSystem
from ..core.system.systems import identity_output
from ..core.system.timedomain import ContinuousTime

__all__ = [
    "SubspaceRelation",
    "RelationCheck",
    "LinearRelationHolds",
    "unconstrained_system",
    "unconstrained_descriptor_system",
    "check_relation",
    "maximal_bisimulation",
    "maximal_simulation",
    "bisimilar",
    "simulated_by",
    "relation_guarantee",
    "ProjectedAbstraction",
    "projected_abstraction",
    "BisimulationReduction",
    "bisimulation_reduction",
]

VDS = "vanderschaft2004equivalence"
MEGAWATI = "megawati2018bisimulation"

#: relative tolerance of the rank decisions (on matrices scaled to norm 1)
RTOL = 1e-10


# ----------------------------------------------------------------------------- systems


def unconstrained_system(A, B, C, E=None, *, name: str = "") -> LinearSystem:
    """The continuous-time :class:`ddma.core.LinearSystem` :math:`\\dot x = A x + B u + E w`,
    :math:`y = C x`, on :math:`\\mathbb{R}^{n_x}` with :math:`u` and :math:`w` free (unbounded
    boxes): the setting of van der Schaft 2004.

    ``B`` may have zero columns (no input), ``E`` defaults to no disturbance.
    """
    from ..core import Box

    A = np.atleast_2d(np.asarray(A, float))
    n = A.shape[0]
    B = np.asarray(B, float).reshape(n, -1)
    C = np.asarray(C, float).reshape(-1, n)
    E = np.zeros((n, 0)) if E is None else np.asarray(E, float).reshape(n, -1)

    def free(k):
        return Box(np.full(k, -np.inf), np.full(k, np.inf))

    return LinearSystem(
        A=A, B=B, E=E, C=C, time=ContinuousTime(), state_space=free(n),
        input_space=free(B.shape[1]),
        disturbance=free(E.shape[1]) if E.shape[1] else None, name=name,
    )  # fmt: skip


def unconstrained_descriptor_system(
    M, A, B, C, E=None, *, name: str = ""
) -> LinearDescriptorSystem:
    """The continuous-time :class:`ddma.core.LinearDescriptorSystem`
    :math:`M \\dot x = A x + B u + E w`, :math:`y = C x`, with :math:`u` and :math:`w` free
    (unbounded boxes): the setting of Megawati and van der Schaft 2018, eq. (1) (there
    :math:`E \\dot x = A x + B u + G d`). ``M`` and ``A`` are :math:`q \\times n_x`; ``B``
    may have zero columns (no input), ``E`` defaults to no disturbance.
    """
    from ..core import Box

    A = np.atleast_2d(np.asarray(A, float))
    q, n = A.shape
    M = np.asarray(M, float).reshape(q, n)
    B = np.asarray(B, float).reshape(q, -1)
    C = np.asarray(C, float).reshape(-1, n)
    E = np.zeros((q, 0)) if E is None else np.asarray(E, float).reshape(q, -1)

    def free(k):
        return Box(np.full(k, -np.inf), np.full(k, np.inf))

    return LinearDescriptorSystem(
        M=M, A=A, B=B, E=E, C=C, time=ContinuousTime(), state_space=free(n),
        input_space=free(B.shape[1]),
        disturbance=free(E.shape[1]) if E.shape[1] else None, name=name,
    )  # fmt: skip


@dataclass(frozen=True)
class _Matrices:
    M: np.ndarray  # descriptor matrix (the identity for an ordinary system)
    A: np.ndarray
    B: np.ndarray
    E: np.ndarray
    C: np.ndarray
    name: str
    descriptor: bool = False


def _matrices(system, which: str) -> _Matrices:
    """The matrices of a continuous-time linear system (ordinary or descriptor) with output
    :math:`y = Cx` and no constant term; refuses anything else (the characterization does not
    cover it)."""
    if isinstance(system, LinearDescriptorSystem):
        if not isinstance(system.time, ContinuousTime):
            raise ValueError(
                f"{which}: the characterization of Megawati and van der Schaft 2018 is for "
                "continuous time; the system is in discrete time"
            )
        if np.any(system.D):
            raise ValueError(f"{which}: the output must be y = C x (D = 0)")
        if system.output_map is not None and not isinstance(system.output_map, _LinearOutput):
            raise ValueError(f"{which}: a custom output map is not covered; give y = C x")
        return _Matrices(
            system.M, system.A, system.B, system.E, system.C, system.name or which, True
        )
    if not isinstance(system, LinearSystem):
        raise TypeError(
            f"{which}: a ddma.core.LinearSystem or LinearDescriptorSystem is needed, got "
            f"{type(system)!r}"
        )
    if not isinstance(system.time, ContinuousTime):
        raise ValueError(
            f"{which}: the characterization of van der Schaft 2004 is for continuous time; "
            "the system is in discrete time"
        )
    if np.any(system.c):
        raise ValueError(f"{which}: a constant term c is not covered (the relations are linear)")
    if np.any(system.D):
        raise ValueError(f"{which}: the output must be y = C x (D = 0)")
    if not (
        system._linear_out
        or (system.output_map in (None, identity_output) and _is_identity_output(system))
    ):
        raise ValueError(f"{which}: a custom output map is not covered; give y = C x")
    n = system.A.shape[0]
    return _Matrices(np.eye(n), system.A, system.B, system.E, system.C, system.name or which)


def _is_identity_output(system) -> bool:
    n = system.A.shape[0]
    return system.C.shape == (n, n) and np.array_equal(system.C, np.eye(n))


# ----------------------------------------------------------------------------- relation


def _as_columns(Z, rows: int) -> np.ndarray:
    """``Z`` as a matrix with ``rows`` rows whose columns span the relation: a 2-D array must
    have exactly ``rows`` rows, a 1-D array exactly ``rows`` entries (one vector)."""
    Z = np.asarray(Z, float)
    if Z.ndim == 1 and Z.shape[0] == rows:
        return Z[:, None]
    if Z.ndim == 2 and Z.shape[0] == rows:
        return Z
    raise ValueError(
        f"a relation in a space of dimension {rows} needs an array with {rows} rows (one "
        f"column per spanning vector), got shape {Z.shape}"
    )


@dataclass(frozen=True, eq=False)
class SubspaceRelation:
    """A linear relation :math:`\\mathcal{R} \\subseteq \\mathbb{R}^{n_1} \\times
    \\mathbb{R}^{n_2}`, given by an orthonormal basis of its columns ``basis`` (shape
    :math:`(n_1 + n_2) \\times r`; the first :math:`n_1` rows are the :math:`x_1` part)."""

    basis: np.ndarray
    n1: int
    n2: int
    rtol: float = RTOL

    def __post_init__(self):
        Z = _as_columns(self.basis, self.n1 + self.n2)
        nrm = np.linalg.norm(Z, 2) if Z.size else 0.0
        Z = _orth(Z / nrm, self.rtol) if nrm > 0 else np.zeros((self.n1 + self.n2, 0))
        Z.setflags(write=False)
        object.__setattr__(self, "basis", Z)

    @classmethod
    def from_spanning(cls, Z, n1: int, n2: int, *, rtol: float = RTOL) -> SubspaceRelation:
        """The span of the columns of ``Z`` (any spanning set, not necessarily a basis)."""
        return cls(_as_columns(Z, n1 + n2), n1, n2, rtol)

    @classmethod
    def graph(cls, H, *, rtol: float = RTOL) -> SubspaceRelation:
        """The graph :math:`\\{(x, Hx)\\}` of the linear map ``H``."""
        H = np.atleast_2d(np.asarray(H, float))
        k, n = H.shape
        return cls(np.vstack([np.eye(n), H]), n, k, rtol)

    @property
    def dim(self) -> int:
        """Dimension :math:`r` of the subspace."""
        return self.basis.shape[1]

    def _proj_rank(self, rows) -> int:
        P = self.basis[rows]
        if P.size == 0:
            return 0
        return int(np.sum(np.linalg.svd(P, compute_uv=False) > self.rtol))

    @property
    def left_dim(self) -> int:
        """Dimension of the projection :math:`\\pi_1(\\mathcal{R})` onto the first system."""
        return self._proj_rank(slice(0, self.n1))

    @property
    def right_dim(self) -> int:
        """Dimension of the projection :math:`\\pi_2(\\mathcal{R})` onto the second system."""
        return self._proj_rank(slice(self.n1, self.n1 + self.n2))

    def total_left(self) -> bool:
        """True when :math:`\\pi_1(\\mathcal{R}) = \\mathbb{R}^{n_1}` (every state of the first
        system is related)."""
        return self.left_dim == self.n1

    def total_right(self) -> bool:
        """True when :math:`\\pi_2(\\mathcal{R}) = \\mathbb{R}^{n_2}`."""
        return self.right_dim == self.n2

    def contains(self, x1, x2, *, atol: float = 1e-9) -> bool:
        """True when :math:`(x_1, x_2) \\in \\mathcal{R}` up to ``atol`` relative to the norm of
        the pair."""
        z = np.concatenate([np.asarray(x1, float).reshape(-1), np.asarray(x2, float).reshape(-1)])
        if z.shape[0] != self.n1 + self.n2:
            raise ValueError(f"a pair of length {self.n1 + self.n2} is needed")
        r = _residual(self.basis, z[:, None])
        return bool(np.linalg.norm(r) <= atol * max(1.0, np.linalg.norm(z)))

    def includes(self, other: SubspaceRelation) -> bool:
        """True when ``other`` is a subspace of this relation."""
        if (other.n1, other.n2) != (self.n1, self.n2):
            return False
        if other.dim == 0:
            return True
        return bool(np.linalg.norm(_residual(self.basis, other.basis), 2) <= 1e3 * self.rtol)

    def inverse(self) -> SubspaceRelation:
        """:math:`\\mathcal{R}^{-1} = \\{(x_2, x_1) : (x_1, x_2) \\in \\mathcal{R}\\}`."""
        Z = np.vstack([self.basis[self.n1 :], self.basis[: self.n1]])
        return SubspaceRelation(Z, self.n2, self.n1, self.rtol)

    def __add__(self, other: SubspaceRelation) -> SubspaceRelation:
        if (other.n1, other.n2) != (self.n1, self.n2):
            raise ValueError("relations between different spaces")
        return SubspaceRelation(np.hstack([self.basis, other.basis]), self.n1, self.n2, self.rtol)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "subspace_relation", "n1": self.n1, "n2": self.n2,
            "basis": self.basis.tolist(), "dim": self.dim,
        }  # fmt: skip


@dataclass(frozen=True, eq=False)
class LinearRelationHolds:
    """Claim: ``relation`` is a bisimulation relation (``one_sided=False``) or a simulation
    relation of the first system by the second (``one_sided=True``) in the sense of van der
    Schaft 2004, Defs. 2.1 and 5.1."""

    relation: SubspaceRelation
    one_sided: bool = False
    systems: tuple = ()
    kind: str = field(default="linear_relation_holds", init=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "claim", "kind": self.kind, "one_sided": self.one_sided,
            "systems": list(self.systems), "relation": self.relation.to_dict(),
        }  # fmt: skip


def _guarantee(
    relation: SubspaceRelation, one_sided: bool, extra=(), systems=(), descriptor=False
) -> Guarantee:
    if descriptor:
        cites = (
            Citation(MEGAWATI, "Def. 4, Prop. 5 (eq. (59)), Algorithm 2")
            if one_sided
            else Citation(MEGAWATI, "Def. 1, Thm. 2 (eq. (30)), Algorithm 1, Prop. 3"),
        )
    elif one_sided:
        cites = (
            Citation(VDS, "Def. 5.1, Prop. 5.2, eq. (44)"),
            Citation(MEGAWATI, "Def. 4, Prop. 5, Algorithm 2 (descriptor form; E = I here)"),
        )
    else:
        cites = (
            Citation(VDS, "Def. 2.1, Thm. 2.10, Algorithm 3.3, Thm. 3.4"),
            Citation(MEGAWATI, "Def. 1, Thm. 2 with Remark 5 (eq. (37)), Algorithm 1, Prop. 3"),
        )
    return Guarantee(
        LinearRelationHolds(relation, one_sided, tuple(systems)),
        assumptions=(
            Assumption(
                "unconstrained",
                "u and w_i range over all of R^{n_u}, R^{n_w_i} (piecewise-continuous "
                "functions); the systems' input and disturbance sets are not used",
            ),
            Assumption(
                "floating_point",
                "rank decisions in floating point on matrices scaled to norm 1: singular "
                "values below rtol count as zero in the recursion, residual norms below "
                "1e3 rtol count as zero in the membership checks; not exact arithmetic",
            ),
        ),
        sources=(*cites, *extra),
        results=("R-0086", "R-0087") if descriptor else ("R-0086",),
        note="simulation relation" if one_sided else "bisimulation relation",
    )


# ----------------------------------------------------------------------------- algebra


def _prepare(m: _Matrices, rtol: float):
    """The equations of a descriptor system in a form better suited to floating point, with
    the same solutions up to an orthogonal change of state coordinates; returns the new
    matrices and the orthogonal :math:`T` with :math:`x = T \\tilde x`.

    With the singular value decomposition :math:`M = U \\Sigma W^\\top` (rank :math:`r`), the
    equations are multiplied on the left by :math:`\\operatorname{diag}(\\Sigma_r^{-1}, I)
    U^\\top` and the state is written :math:`x = W \\tilde x`, so the new descriptor matrix is
    :math:`\\operatorname{diag}(I_r, 0)` (the form (8) of the source; for an invertible
    :math:`M` the explicit form); the algebraic rows of :math:`[\\tilde A, \\tilde B, \\tilde E]`
    are divided by their norms. Left multiplication of a system's equations by an invertible
    matrix keeps conditions (30a)-(30d), and an invertible change of state coordinates maps
    relations to relations [elementary, R-0087 step 1]. Without this, the subspace recursion
    loses accuracy by about the condition number of :math:`M` per round. Ordinary systems are
    returned unchanged (:math:`T = I`)."""
    q, n = m.M.shape
    if not m.descriptor:
        return m, np.eye(n)
    U, sv, Wt = np.linalg.svd(m.M, full_matrices=True)
    top = sv[0] if sv.size else 0.0
    r = int(np.sum(sv > 1e3 * rtol * top)) if top > 0 else 0
    L = U.T.copy()
    L[:r] /= sv[:r, None]
    W = Wt.T
    A, B, E = L @ m.A @ W, L @ m.B, L @ m.E
    Mn = np.zeros((q, n))
    Mn[:r, :r] = np.eye(r)
    rest = np.hstack([A[r:], B[r:], E[r:]])
    nrm = np.linalg.norm(rest, axis=1)
    nrm[nrm == 0] = 1.0
    A[r:], B[r:], E[r:] = A[r:] / nrm[:, None], B[r:] / nrm[:, None], E[r:] / nrm[:, None]
    A, B, E, C = (_clean(Y) for Y in (A, B, E, m.C @ W))
    return _Matrices(Mn, A, B, E, C, m.name, True), W


class _Pair:
    """The stacked matrices of the pair :math:`(\\Sigma_1, \\Sigma_2)`, ordinary
    (:math:`M_i = I`) or descriptor systems, with their consistent subspaces."""

    def __init__(self, s1, s2, rtol: float):
        m1, m2 = _matrices(s1, "system 1"), _matrices(s2, "system 2")
        (m1, T1), (m2, T2) = _prepare(m1, rtol), _prepare(m2, rtol)
        if m1.B.shape[1] != m2.B.shape[1]:
            raise ValueError(
                f"the systems need the same input dimension, got {m1.B.shape[1]} and "
                f"{m2.B.shape[1]}"
            )
        if m1.C.shape[0] != m2.C.shape[0]:
            raise ValueError(
                f"the systems need the same output dimension, got {m1.C.shape[0]} and "
                f"{m2.C.shape[0]}"
            )
        self.n1, self.n2 = m1.A.shape[1], m2.A.shape[1]
        n1, n2 = self.n1, self.n2
        self.descriptor = m1.descriptor or m2.descriptor
        self.rtol = rtol

        def diag(X1, X2):
            return np.block(
                [[X1, np.zeros((X1.shape[0], X2.shape[1]))],
                 [np.zeros((X2.shape[0], X1.shape[1])), X2]]
            )  # fmt: skip

        # each condition keeps its meaning when A_x, M_x, B_x, C_x are multiplied by a
        # nonzero number and E_i by any nonzero number, so each is scaled to norm 1 first
        # orthogonal change of state coordinates of the prepared form (identity for
        # ordinary systems): x = T x~; relations are computed in x~ and mapped back
        self.T = diag(T1, T2)
        self.A = _unit(diag(m1.A, m2.A))
        self.M = _unit(diag(m1.M, m2.M))
        self.B = _unit(np.vstack([m1.B, m2.B]))
        self.C = _unit(np.hstack([m1.C, -m2.C]))
        for name, X in (("A", self.A), ("M", self.M), ("B", self.B), ("C", self.C)):
            small = X[(X != 0) & (np.abs(X) < 1e3 * rtol)]
            if small.size:
                raise ValueError(
                    f"the stacked {name} has nonzero entries below {1e3 * rtol:g} of its norm "
                    "(time scales or gains too far apart): the rank decisions would treat them "
                    "as zero and could relate systems that are not related; rescale the states, "
                    "lower rtol, or, if they are round-off (e.g. from T A T^-1), set them to zero"
                )
        E1 = _orth(_unit(m1.E), rtol)
        E2 = _orth(_unit(m2.E), rtol)
        # im E_1 x im E_2 in the space of the q_1 + q_2 equations
        self.Ebar = diag(E1, E2)
        # consistent subspaces V_i* (Megawati and van der Schaft 2018, eq. (2)); the
        # identity for an ordinary system
        if m1.descriptor:
            V1 = consistent_subspace(m1.M, m1.A, m1.B, m1.E, rtol=rtol)
        else:
            V1 = np.eye(n1)
        if m2.descriptor:
            V2 = consistent_subspace(m2.M, m2.A, m2.B, m2.E, rtol=rtol)
        else:
            V2 = np.eye(n2)
        self.V1, self.V2 = V1, V2
        self.consistent = V1 is not None and V2 is not None
        if self.consistent:
            # G_i^x = M_i^{-1}(im E_i) cap V_i* (eq. (38)); im E_i itself when M_i = I
            G1 = self._preimage(_unit(m1.M), E1, V1) if m1.descriptor else E1
            G2 = self._preimage(_unit(m2.M), E2, V2) if m2.descriptor else E2
            self.E1 = np.vstack([G1, np.zeros((n2, G1.shape[1]))])  # G_1^x x 0
            self.E2 = np.vstack([np.zeros((n1, G2.shape[1])), G2])  # 0 x G_2^x

    def internal(self, V) -> np.ndarray:
        """A basis in the original coordinates mapped to the prepared ones."""
        return self.T.T @ V

    def external(self, V) -> np.ndarray:
        """A basis in the prepared coordinates mapped back to the original ones."""
        return self.T @ V

    def _preimage(self, M, E, V) -> np.ndarray:
        """Orthonormal basis of :math:`M^{-1}(\\operatorname{im} E) \\cap \\operatorname{im} V`."""
        if V.shape[1] == 0:
            return V
        S = _orth(E, self.rtol) if E.size else np.zeros((M.shape[0], 0))
        P = _null(_residual(S, M @ V), self.rtol)
        return _orth(V @ P, self.rtol) if P.shape[1] else np.zeros((V.shape[0], 0))

    def _image_space(self, V) -> np.ndarray:
        """Orthonormal basis of :math:`M_\\times \\mathcal{R} + \\operatorname{im}
        \\operatorname{diag}(E_1, E_2)` for :math:`\\mathcal{R} = \\operatorname{im} V`."""
        return _orth(np.hstack([self.M @ V, self.Ebar]), self.rtol)

    def largest_bd(self) -> np.ndarray:
        """Orthonormal basis of the largest subspace with (b) and (d)."""
        n, tol = self.n1 + self.n2, self.rtol
        V = np.eye(n)
        for _ in range(n + 2):
            if V.shape[1] == 0:
                return V
            S = self._image_space(V)  # M_x R^j + E
            M = np.vstack([self.C @ V, _residual(S, self.A @ V)])
            # the same threshold as the membership checks (1e3 rtol): round-off in the
            # residual grows with the conditioning of M_x V, and a direction kept here is
            # checked again by (b) and (d) through the final checks of the callers
            P = _null(M, 1e3 * tol)
            if P.shape[1] == V.shape[1]:
                return V
            V = _orth(V @ P, tol) if P.shape[1] else np.zeros((n, 0))
        raise RuntimeError("the subspace recursion did not stop")  # pragma: no cover

    # the four conditions on a basis V of R
    def _within(self, V, X) -> bool:
        S = self._image_space(V)
        return bool(X.shape[1] == 0 or np.linalg.norm(_residual(S, X), 2) <= 1e3 * self.rtol)

    def cond_a(self, V, one_sided: bool) -> bool:
        if not self.consistent:
            return False

        def inside(X, W):  # im X within R + im W
            if X.shape[1] == 0:
                return True
            S = _orth(np.hstack([V, W]), self.rtol)
            return bool(np.linalg.norm(_residual(S, X), 2) <= 1e3 * self.rtol)

        left = inside(self.E1, self.E2)
        return left if one_sided else left and inside(self.E2, self.E1)

    def cond_b(self, V) -> bool:
        return self._within(V, self.A @ V) if V.shape[1] else True

    def cond_c(self, V) -> bool:
        return self._within(V, self.B)

    def cond_d(self, V) -> bool:
        return bool(V.shape[1] == 0 or np.linalg.norm(self.C @ V, 2) <= 1e3 * self.rtol)


@dataclass(frozen=True)
class RelationCheck:
    """Which conditions of `vanderschaft2004equivalence`, Thm. 2.10 (eq. (14)), a subspace
    satisfies; ``a`` is the one-sided version (Prop. 5.2 (a)) when ``one_sided``."""

    a: bool
    b: bool
    c: bool
    d: bool
    one_sided: bool = False
    #: False when a system's consistent subspace is empty (then no relation exists and
    #: ``a`` is False: its subspaces are not defined)
    consistent: bool = True

    @property
    def holds(self) -> bool:
        """True when all four conditions hold (and both consistent subspaces are nonempty)."""
        return self.consistent and self.a and self.b and self.c and self.d

    def failed(self) -> tuple:
        """The names of the conditions that fail (``"consistent"`` first when a consistent
        subspace is empty)."""
        head = () if self.consistent else ("consistent",)
        return head + tuple(k for k in "abcd" if not getattr(self, k))


def check_relation(
    relation, system1, system2, *, one_sided: bool = False, rtol: float = RTOL
) -> RelationCheck:
    """Check whether ``relation`` (a :class:`SubspaceRelation`, or an array whose columns
    span it) is a bisimulation relation between ``system1`` and ``system2``, or with
    ``one_sided=True`` a simulation relation of ``system1`` by ``system2``.

    Ordinary systems: conditions (a)-(d) of `vanderschaft2004equivalence`, Thm. 2.10 (eq.
    (14)); one-sided (a) from Prop. 5.2 (eq. (43)). Descriptor systems
    (:class:`ddma.core.LinearDescriptorSystem`, or one of each): conditions (30a)-(30d) of
    `megawati2018bisimulation`, Thm. 2, with the consistent subspaces :math:`\\mathcal{V}_i^*` in
    (a); one-sided (a) from their Prop. 5 (eq. (59)). Thm. 2 and Prop. 5 assume
    :math:`\\pi_i(\\mathcal{R}) \\subseteq \\mathcal{V}_i^*`; this is not checked separately
    because (b) and (c) imply it (the source, after eq. (31); R-0087 step 1), so the four
    conditions are a complete test. When a consistent subspace is empty no relation exists and
    the result says ``consistent=False``.
    """
    pair = _Pair(system1, system2, rtol)
    R = relation
    if not isinstance(R, SubspaceRelation):
        R = SubspaceRelation.from_spanning(R, pair.n1, pair.n2, rtol=rtol)
    if (R.n1, R.n2) != (pair.n1, pair.n2):
        raise ValueError(
            f"the relation lives in R^{R.n1} x R^{R.n2}, not R^{pair.n1} x R^{pair.n2}"
        )
    V = pair.internal(R.basis)
    return RelationCheck(
        pair.cond_a(V, one_sided), pair.cond_b(V), pair.cond_c(V), pair.cond_d(V), one_sided,
        pair.consistent,
    )  # fmt: skip


def _maximal_with_pair(system1, system2, one_sided: bool, rtol: float):
    pair = _Pair(system1, system2, rtol)
    if not pair.consistent:  # Def. 1 needs pi_i(R) in V_i*, impossible when V_i* is empty
        return None, pair
    V = pair.largest_bd()
    if not pair.cond_a(V, one_sided) or not pair.cond_c(V):
        return None, pair
    return SubspaceRelation(pair.external(V), pair.n1, pair.n2, rtol), pair


def _maximal(system1, system2, one_sided: bool, rtol: float):
    return _maximal_with_pair(system1, system2, one_sided, rtol)[0]


def maximal_bisimulation(system1, system2, *, rtol: float = RTOL):
    """The largest bisimulation relation between two continuous-time linear systems
    :math:`\\dot x_i = A_i x_i + B_i u + E_i w_i`, :math:`y_i = C_i x_i`, or between two
    descriptor systems :math:`M_i \\dot x_i = A_i x_i + B_i u + E_i w_i` (or one of each), or
    ``None`` when there is none (always ``None`` when a consistent subspace is empty).

    Ordinary systems: `vanderschaft2004equivalence`, Algorithm 3.3 and Thm. 3.4, and the text
    after Thm. 3.4 for the check of (c); descriptor systems: `megawati2018bisimulation`,
    Algorithm 1 and Prop. 3. Condition (a) checked once at the end [elementary, R-0086 step
    1; for descriptor systems R-0087 step 1]. Returns a :class:`SubspaceRelation` (its
    guarantee: :func:`relation_guarantee`) or ``None``.
    """
    return _maximal(system1, system2, False, rtol)


def maximal_simulation(system1, system2, *, rtol: float = RTOL):
    """The largest simulation relation of ``system1`` by ``system2`` (ordinary systems:
    `vanderschaft2004equivalence`, Def. 5.1, Prop. 5.2, recursion (44); descriptor systems:
    `megawati2018bisimulation`, Def. 4, Prop. 5, Algorithm 2), or ``None`` when there is none.
    Condition (a) one-sided, checked once at the end [elementary, R-0086 step 1; R-0087 step 1
    for descriptor systems]."""
    return _maximal(system1, system2, True, rtol)


def bisimilar(system1, system2, *, rtol: float = RTOL) -> bool:
    """True when the systems are bisimilar: the largest bisimulation relation exists and
    relates every consistent state of both, :math:`\\pi_i(\\mathcal{R}) = \\mathcal{V}_i^*`
    (`vanderschaft2004equivalence`, Def. 2.5 and Cor. 3.5, where :math:`\\mathcal{V}_i^* =
    \\mathbb{R}^{n_i}`; `megawati2018bisimulation`, Def. 2 and Cor. 2). Bisimilar systems have
    the same external behaviour, the set of input-output pairs (Prop. 2.14; Megawati Prop. 4)."""
    R, pair = _maximal_with_pair(system1, system2, False, rtol)
    return R is not None and R.left_dim == pair.V1.shape[1] and R.right_dim == pair.V2.shape[1]


def simulated_by(system1, system2, *, rtol: float = RTOL) -> bool:
    """True when ``system1`` is simulated by ``system2``: the largest simulation relation
    exists and relates every consistent state of ``system1``, :math:`\\pi_1(\\mathcal{S}) =
    \\mathcal{V}_1^*` (`vanderschaft2004equivalence`, Def. 5.1; `megawati2018bisimulation`,
    Def. 4)."""
    S, pair = _maximal_with_pair(system1, system2, True, rtol)
    return S is not None and S.left_dim == pair.V1.shape[1]


def relation_guarantee(
    relation: SubspaceRelation, system1, system2, *, one_sided: bool = False, rtol: float = RTOL
) -> Guarantee:
    """The guarantee that ``relation`` is a bisimulation relation between ``system1`` and
    ``system2`` (with ``one_sided=True``: a simulation relation of ``system1`` by
    ``system2``), for example a relation returned by :func:`maximal_bisimulation` or
    :func:`maximal_simulation`. The relation is checked with :func:`check_relation` first;
    a :class:`ValueError` names the failing conditions. Published (ordinary systems:
    `vanderschaft2004equivalence`, Thm. 2.10, Prop. 5.2; descriptor systems:
    `megawati2018bisimulation`) with the elementary step 1 of R-0086 (and the steps of R-0087
    when a system is a descriptor system);
    the claim records the names of the two systems."""
    chk = check_relation(relation, system1, system2, one_sided=one_sided, rtol=rtol)
    if not chk.holds:
        raise ValueError(f"the relation fails condition(s) {chk.failed()}: no guarantee")
    names = (system1.name or "system 1", system2.name or "system 2")
    descriptor = isinstance(system1, LinearDescriptorSystem) or isinstance(
        system2, LinearDescriptorSystem
    )
    return _guarantee(relation, one_sided, systems=names, descriptor=descriptor)


# ----------------------------------------------------------------------------- abstraction


@dataclass(frozen=True, eq=False)
class ProjectedAbstraction:
    """The result of :func:`projected_abstraction`: the abstract system (a
    :class:`ddma.core.LinearSystem`, or a :class:`ddma.core.LinearDescriptorSystem` when the
    given system is one), the map ``H`` and the simulation relation (:math:`\\{(x, Hx)\\}`,
    for a descriptor system :math:`\\{(x, Hx) : x \\in \\mathcal{V}^*\\}`) with its
    guarantee."""

    system: LinearSystem | LinearDescriptorSystem
    H: np.ndarray
    relation: SubspaceRelation
    guarantee: Guarantee


def projected_abstraction(system, H, *, rtol: float = RTOL, name: str = "") -> ProjectedAbstraction:
    """The abstraction of :math:`\\dot x = A x + B u + E w`, :math:`y = C x` on :math:`z = Hx`:

    .. math::

        \\dot z = H A H^+ z + H B u + [H E,\\; H A K]\\, \\bar w, \\qquad y = C H^+ z,

    with :math:`K` a basis of :math:`\\ker H`; ``H`` must be surjective (full row rank) with
    :math:`\\ker H \\subseteq \\ker C`. The disturbance matrix returned is an orthonormal basis
    of :math:`\\operatorname{im}[HE, HAK]` (same image, so the same system up to a change of
    disturbance coordinates). For an ordinary system the graph :math:`\\{(x, Hx)\\}` is a
    simulation relation of the system by the abstraction: `vanderschaft2004equivalence`,
    eqs. (45)-(49) and the text after them (:math:`\\bar C = C H^+`; proof written out in
    R-0086 step 2). The relation is checked with :func:`check_relation` before it is
    returned.

    For a descriptor system :math:`M \\dot x = A x + B u + E w` the abstraction is the
    source's descriptor form (eq. (63)),

    .. math::

        M H^+ \\dot z = A H^+ z + B u + [E,\\; M K,\\; A K]\\, \\bar w, \\qquad y = C H^+ z,

    and the relation returned is :math:`\\{(x, Hx) : x \\in \\mathcal{V}^*\\}`, the graph
    restricted to the consistent subspace. The source states the whole graph; it maps
    solutions to solutions, but it is a simulation relation in the sense of Def. 4 (which
    asks :math:`\\pi_1 \\subseteq \\mathcal{V}^*`) only when :math:`\\mathcal{V}^* =
    \\mathbb{R}^n`, so ddma restricts it [elementary, R-0087 step 2]. Raises
    ``ValueError`` when :math:`\\mathcal{V}^*` is empty.
    """
    m = _matrices(system, "system")
    if m.descriptor:
        return _projected_descriptor(system, m, H, rtol, name)
    H = np.atleast_2d(np.asarray(H, float))
    k, n = H.shape
    if n != m.A.shape[0]:
        raise ValueError(f"H must have {m.A.shape[0]} columns, got {n}")
    Hs = _unit(H)
    if _orth(Hs.T, rtol).shape[1] != k:
        raise ValueError("H must be surjective (full row rank)")
    K = _null(Hs, rtol)
    if K.shape[1] and np.linalg.norm(_unit(m.C) @ K, 2) > 1e3 * rtol:
        raise ValueError("ker H must lie in ker C (the output must be a function of z = Hx)")
    Hp = np.linalg.pinv(H)
    Ebar = np.hstack([H @ m.E, H @ m.A @ K])
    Ebar = _orth(Ebar, rtol * max(1.0, np.linalg.norm(Ebar, 2) if Ebar.size else 1.0))
    abstract = unconstrained_system(
        H @ m.A @ Hp, H @ m.B, m.C @ Hp, Ebar, name=name or f"{m.name}/H"
    )
    rel = SubspaceRelation.graph(H, rtol=rtol)
    chk = check_relation(rel, system, abstract, one_sided=True, rtol=rtol)
    if not chk.holds:  # pragma: no cover - a numerical failure, not a math one
        raise RuntimeError(f"the graph of H failed the simulation conditions {chk.failed()}")
    g = _guarantee(rel, True, (Citation(VDS, "Sec. 5, eqs. (45)-(49)"),), (m.name, abstract.name))
    return ProjectedAbstraction(abstract, H, rel, g)


def _clean(X: np.ndarray) -> np.ndarray:
    """``X`` with entries below 1e-13 of its norm set to zero (round-off from the
    pseudo-inverse, which the scale check of the pair would otherwise refuse)."""
    X = np.array(X, float)
    if X.size:
        X[np.abs(X) <= 1e-13 * np.linalg.norm(X, 2)] = 0.0
    return X


def _projected_descriptor(system, m: _Matrices, H, rtol: float, name: str) -> ProjectedAbstraction:
    H = np.atleast_2d(np.asarray(H, float))
    k, n = H.shape
    if n != m.A.shape[1]:
        raise ValueError(f"H must have {m.A.shape[1]} columns, got {n}")
    Hs = _unit(H)
    if _orth(Hs.T, rtol).shape[1] != k:
        raise ValueError("H must be surjective (full row rank)")
    K = _null(Hs, rtol)
    if K.shape[1] and np.linalg.norm(_unit(m.C) @ K, 2) > 1e3 * rtol:
        raise ValueError("ker H must lie in ker C (the output must be a function of z = Hx)")
    V = system.consistent_basis()
    if V is None:
        raise ValueError("the consistent subspace is empty: the system has no runs to abstract")
    Hp = np.linalg.pinv(H)
    Ebar = np.hstack([m.E, m.M @ K, m.A @ K])
    Ebar = _orth(Ebar, rtol * max(1.0, np.linalg.norm(Ebar, 2) if Ebar.size else 1.0))
    abstract = unconstrained_descriptor_system(
        *(_clean(X) for X in (m.M @ Hp, m.A @ Hp, m.B, m.C @ Hp, Ebar)),
        name=name or f"{m.name}/H",
    )
    rel = SubspaceRelation.from_spanning(np.vstack([V, H @ V]), n, k, rtol=rtol)
    chk = check_relation(rel, system, abstract, one_sided=True, rtol=rtol)
    if not chk.holds:  # pragma: no cover - a numerical failure, not a math one
        raise RuntimeError(
            f"the restricted graph of H failed the simulation conditions {chk.failed()}"
        )
    g = _guarantee(
        rel, True, (Citation(MEGAWATI, "Sec. 5, eq. (63); graph restricted to V* by R-0087"),),
        (m.name, abstract.name), descriptor=True,
    )  # fmt: skip
    return ProjectedAbstraction(abstract, H, rel, g)


# ----------------------------------------------------------------------------- reduction


@dataclass(frozen=True, eq=False)
class BisimulationReduction:
    """The result of :func:`bisimulation_reduction`: the reduced system :math:`\\Sigma_R`, the
    factored-out subspace :math:`\\bar{\\mathcal{R}}` (orthonormal basis ``kernel``), the
    projection :math:`\\Pi` (orthonormal rows, :math:`x_R = \\Pi x`), the disturbance feedback
    :math:`K` with :math:`(A + EK)\\bar{\\mathcal{R}} \\subseteq \\bar{\\mathcal{R}}`, and the
    bisimulation relation :math:`\\{(x, \\Pi x)\\}` with its guarantee."""

    system: LinearSystem
    kernel: np.ndarray
    projection: np.ndarray
    feedback: np.ndarray
    relation: SubspaceRelation
    guarantee: Guarantee


def _largest_kernel(system, rtol: float) -> np.ndarray:
    """:math:`\\bar{\\mathcal{R}}^* = \\{x : (x, 0) \\in \\mathcal{R}^*\\}` for the largest
    bisimulation :math:`\\mathcal{R}^*` of the system with itself (eq. (37) with Sec. 4)."""
    R = maximal_bisimulation(system, system, rtol=rtol)
    if R is None:  # pragma: no cover - the identity is always one (Prop. 4.1)
        raise RuntimeError("no bisimulation of the system with itself (numerical failure)")
    n = R.n1
    Z1, Z2 = R.basis[:n], R.basis[n:]
    return _orth(Z1 @ _null(Z2, rtol), rtol)


def bisimulation_reduction(system, kernel=None, *, rtol: float = RTOL, name: str = ""):
    """Reduce :math:`\\dot x = A x + B u + E w`, :math:`y = C x` by bisimulation: factor out a
    subspace :math:`\\bar{\\mathcal{R}}` with

    .. math::

        A \\bar{\\mathcal{R}} \\subseteq \\bar{\\mathcal{R}} + \\operatorname{im} E, \\qquad
        \\bar{\\mathcal{R}} \\subseteq \\ker C

    (`vanderschaft2004equivalence`, Thm. 4.2, eq. (29): the subspaces of bisimulation
    equivalence relations of the system with itself). The reduced system (eqs. (30)-(35)) is

    .. math::

        \\dot x_R = \\Pi (A + EK) \\Pi^\\top x_R + \\Pi B u + \\Pi E w,
        \\qquad y = C \\Pi^\\top x_R,

    with :math:`\\Pi` an orthonormal basis of :math:`\\bar{\\mathcal{R}}^\\perp` as rows
    (coordinates on the quotient :math:`\\mathbb{R}^n / \\bar{\\mathcal{R}}`) and :math:`K` a
    feedback with :math:`(A + EK)\\bar{\\mathcal{R}} \\subseteq \\bar{\\mathcal{R}}` (eq. (31)).
    It is bisimilar to the system through :math:`\\{(x, \\Pi x)\\}` (Prop. 4.3, eq. (36)).

    ``kernel`` (columns spanning :math:`\\bar{\\mathcal{R}}`) defaults to
    :math:`\\bar{\\mathcal{R}}^*` of the largest bisimulation of the system with itself, the
    largest controlled invariant subspace in :math:`\\ker C`; the result is then the smallest
    system bisimilar to the given one by reduction (Prop. 4.3). Without disturbances
    :math:`\\bar{\\mathcal{R}}^*` is the unobservable subspace and the result is observable
    (Cor. 6.4). A given ``kernel`` failing eq. (29) raises :class:`ValueError`; the relation is
    checked with :func:`check_relation` before it is returned.
    """
    m = _matrices(system, "system")
    if m.descriptor:
        raise ValueError(
            "reduction by bisimulation is built for ordinary systems x' = A x + B u + E w "
            "(van der Schaft 2004, Sec. 4); a descriptor system is not covered"
        )
    n = m.A.shape[0]
    if kernel is None:
        V = _largest_kernel(system, rtol)
    else:
        V = _as_columns(kernel, n)
        nrm = np.linalg.norm(V, 2) if V.size else 0.0
        V = _orth(V / nrm, rtol) if nrm > 0 else np.zeros((n, 0))
        As, Es, Cs = _unit(m.A), _orth(_unit(m.E), rtol), _unit(m.C)
        if V.shape[1]:
            S = _orth(np.hstack([V, Es]), rtol)
            if np.linalg.norm(_residual(S, As @ V), 2) > 1e3 * rtol:
                raise ValueError("the kernel is not controlled invariant: A R not in R + im E")
            if np.linalg.norm(Cs @ V, 2) > 1e3 * rtol:
                raise ValueError("the kernel is not inside ker C")
    r = V.shape[1]
    if r == n:
        raise ValueError(
            "the whole state space would be factored out (C = 0): the reduced system has no state"
        )
    # (A + E K) V = V X: solve A V = V X + E Y in least squares, K = -Y V^T
    if r:
        M = np.hstack([V, m.E])
        coef = np.linalg.lstsq(M, m.A @ V, rcond=None)[0]
        K = -coef[r:] @ V.T
    else:
        K = np.zeros((m.E.shape[1], n))
    Pi = _null(V.T, rtol).T if r else np.eye(n)
    Q = Pi.T
    reduced = unconstrained_system(
        Pi @ (m.A + m.E @ K) @ Q,
        Pi @ m.B,
        m.C @ Q,
        Pi @ m.E if m.E.shape[1] else None,
        name=name or f"{m.name}/R",
    )
    rel = SubspaceRelation.graph(Pi, rtol=rtol)
    chk = check_relation(rel, system, reduced, rtol=rtol)
    if not chk.holds or not (rel.total_left() and rel.total_right()):  # pragma: no cover
        raise RuntimeError(f"the graph of the projection failed conditions {chk.failed()}")
    g = _guarantee(
        rel, False, (Citation(VDS, "Sec. 4, Thm. 4.2, Prop. 4.3, eqs. (29)-(36)"),),
        (m.name, reduced.name),
    )  # fmt: skip
    return BisimulationReduction(reduced, V, Pi, K, rel, g)
