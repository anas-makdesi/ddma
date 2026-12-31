"""Data-driven reachability with matrix zonotopes (Alanwar, Koch, Allgöwer and Johansson,
IEEE TAC 68(5), 2023; roadmap M3.3), linear part: Algorithms 1, 2 and 3 of the source.

The system is an unknown discrete-time linear system with process noise in a known zonotope,

.. math:: x(k+1) = A_{tr} x(k) + B_{tr} u(k) + w(k), \\qquad w(k) \\in \\mathcal{Z}_w,

([alanwar2023datadriven], eq. (22)). From data :math:`X_-, U_-, X_+` (columns
:math:`x(k), u(k), x(k+1)`; ddma's :class:`~ddma.core.TransitionData` holds them as rows) the
method builds a set of models that contains every :math:`[A\\ B]` consistent with the data and
the noise bound, and propagates the reachable sets with all of them at once:

- :func:`consistent_models` (Lemma 1, eq. (23)): the matrix zonotope
  :math:`\\mathcal{M}_\\Sigma = (X_+ - \\mathcal{M}_w) [X_-; U_-]^\\dagger`, where
  :math:`\\mathcal{M}_w` is the noise matrix zonotope of eqs. (8)-(10)
  (:meth:`ddma.core.MatrixZonotope.from_zonotope_columns`);
- :func:`consistent_models_constrained` (Alg. 2, lines 2-6, eqs. (27)-(31)): the
  constrained matrix zonotope :math:`\\mathcal{N}_\\Sigma`, the same set cut by the
  condition that :math:`X_+ - W_-` vanishes on the kernel of :math:`[X_-; U_-]` (only such
  noise matrices can be explained by some model);
- :func:`with_side_information` (Alg. 3, lines 7-14, eqs. (32)-(36)): prior knowledge
  :math:`|\\bar Q [A\\ B] - \\bar Y| \\le \\bar R` (elementwise) added as constraints with
  new factors;
- :func:`reachable_sets` (Alg. 1 line 4, Alg. 2 line 8, Alg. 3 line 16):
  :math:`\\mathcal{R}_{k+1} = \\mathcal{M} (\\mathcal{R}_k \\times \\mathcal{U}_k) +
  \\mathcal{Z}_w` with the product of :meth:`ddma.core.ConstrainedMatrixZonotope.times`
  (Prop. 2), optionally followed by order reduction (Remark 5; the source's code reduces
  with Girard's method after every step).

Guarantee (Thms. 1-3; theory register R-0088): when :math:`[X_-; U_-]` has full row rank, the
true model lies in each of these sets (Lemma 1; Thm. 2's proof; Thm. 3's proof), and every
computed :math:`\\mathcal{R}_k` contains the exact reachable set of Def. 4 for every input
sequence with :math:`u(k) \\in \\mathcal{U}_k` and every noise sequence in
:math:`\\mathcal{Z}_w`. This holds for any data that the system produced with noise in
:math:`\\mathcal{Z}_w`, whatever the inputs and noise were (a worst-case statement, no
probability).

Two reading notes (both on the review queue, F-184 and F-188):

- Remark 4 of the source calls the product of a matrix zonotope and a zonotope exact; it is
  an enclosure (see :meth:`ddma.core.ConstrainedMatrixZonotope.times`). Theorems 1-3 only
  need the enclosure, so the guarantee is unaffected.
- Remark 3 states :math:`\\mathcal{R}_k \\subseteq \\bar{\\mathcal{R}}^s_k \\subseteq
  \\bar{\\mathcal{R}}_k \\subseteq \\hat{\\mathcal{R}}_k`. The first inclusion is Thm. 3.
  The others compare enclosures computed by different products and reductions; ddma checks
  them numerically in the reproduction and does not rely on them.

The one-step map is also offered as a successor oracle
(:class:`MatrixZonotopeOracle`, :mod:`ddma.core.bound.oracles`), the form in which the comparison
harness turns it into a grid abstraction.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import (
    Assumption,
    Box,
    Citation,
    ConstrainedMatrixZonotope,
    ConstrainedZonotope,
    Guarantee,
    MatrixZonotope,
    ReachSetInclusion,
    TooFewSamples,
    Zonotope,
)

__all__ = [
    "SOURCE",
    "ConstrainedMatrixZonotopeOracle",
    "DataDrivenReach",
    "MatrixZonotopeOracle",
    "consistent_models",
    "consistent_models_constrained",
    "constrained_models_from_regressor",
    "data_columns",
    "models_from_regressor",
    "noise_zonotope",
    "reach_guarantee",
    "reach_step",
    "reachable_sets",
    "right_inverse",
    "with_side_information",
]

#: bibliography key of the source
SOURCE = "alanwar2023datadriven"

#: relative size below which a singular value of a constraint matrix counts as zero
RANK_RTOL = 1e-10

#: largest accepted condition number of the data matrix [X_-; U_-] with its rows scaled to
#: norm 1 (the relative rounding error of the models is about this number times 1e-16)
MAX_CONDITION = 1e8

_NO_MODEL = (
    "no model in the set meets the side information: it contradicts the data or the noise bound"
)


# ----------------------------------------------------------------------------- data


def data_columns(data, inputs=None, successors=None):
    """The data matrices :math:`(X_-, U_-, X_+)` of the source (Sec. II-B), one column per
    transition: from a :class:`~ddma.core.TransitionData` (rows :math:`x_i, u_i, x_i^+`),
    or from three arrays ``data, inputs, successors`` with one transition per row (ddma's
    convention). The transitions may come from any number of trajectories, in any order:
    the method only uses the columns, never the order (Lemma 1)."""
    if inputs is None and successors is None and hasattr(data, "successors"):
        X, U, Xn = data.states, data.inputs, data.successors
        if X is None:
            raise ValueError("the method needs exact states (output-only data given)")
        if not data.sampling.exact_states:
            raise ValueError(
                "these states were read with an error; use "
                "ddma.methods.matrix_zonotope_measurement_noise"
            )
    else:
        X, U, Xn = data, inputs, successors
    X = np.atleast_2d(np.asarray(X, float))
    Xn = np.atleast_2d(np.asarray(Xn, float))
    U = np.asarray(U, float).reshape(X.shape[0], -1)
    if Xn.shape != X.shape:
        raise ValueError(f"states {X.shape} and successors {Xn.shape} must have the same shape")
    return X.T.copy(), U.T.copy(), Xn.T.copy()


def noise_zonotope(W, n: int | None = None) -> Zonotope:
    """The noise zonotope :math:`\\mathcal{Z}_w` from a :class:`~ddma.core.Zonotope`, a
    bounded :class:`~ddma.core.Box`, a pair ``(w_lo, w_hi)``, or ``None``/0 (no noise: the
    point 0 of dimension ``n``)."""
    if isinstance(W, Zonotope):
        return W
    if isinstance(W, Box):
        return Zonotope.from_box(W)
    if W is None or (np.ndim(W) == 0 and float(W) == 0.0):
        if n is None:
            raise ValueError("give the dimension n for a zero noise set")
        return Zonotope(np.zeros(n))
    lo, hi = (np.asarray(a, float).reshape(-1) for a in W)
    return Zonotope.from_box(Box(lo, hi))


def right_inverse(H, name: str = "[X_-; U_-]", rows: str = "n_x + n_u") -> np.ndarray:
    """The right inverse :math:`H^\\dagger` of the regressor matrix :math:`H` (one column per
    transition; :math:`[X_-; U_-]` in Algs. 1-3), after the rank check
    (Lemma 1, Remark 1) and a conditioning check: the rounding error of the models grows with
    the condition number of H, so data only just of full rank are refused
    (:data:`MAX_CONDITION`). Both use :math:`H_s` with rows of norm 1, :math:`H = D H_s`, so
    that the units of the states do not matter: :math:`H^\\dagger = H_s^\\dagger D^{-1}` for
    full row rank [elementary]. ``name`` and ``rows`` name the matrix and its number of rows
    in the error messages."""
    H = np.atleast_2d(np.asarray(H, float))
    d = np.linalg.norm(H, axis=1)
    Hs = H / np.where(d > 0, d, 1.0)[:, None]  # a zero row stays zero: rank deficient
    r = np.linalg.matrix_rank(Hs)
    if r < H.shape[0]:
        raise TooFewSamples(
            f"{name} has rank {r} < {H.shape[0]} = {rows}: the data do not excite the "
            f"system enough (Lemma 1 of {SOURCE} needs full row rank; Remark 1: use "
            "persistently exciting inputs or more data)"
        )
    cond = float(np.linalg.cond(Hs))
    if cond > MAX_CONDITION:
        raise TooFewSamples(
            f"{name} is almost rank deficient (condition number {cond:.1e} with scaled "
            f"rows, limit {MAX_CONDITION:.0e}): rounding would spoil the set of models; use "
            "more exciting inputs or more data"
        )
    return np.linalg.pinv(Hs) / d


def _describe(Zw) -> dict:
    """A noise zonotope as plain data (for the annotations of a set of models)."""
    return {
        "center": np.asarray(Zw.center, float).tolist(),
        "generators": np.asarray(Zw.generators, float).tolist(),
    }


def _columns(matrices, rows: int) -> np.ndarray:
    """The vectorised matrices as columns, shape (rows, number); no matrix: (rows, 0)."""
    if len(matrices) == 0:
        return np.zeros((rows, 0))
    return np.stack([np.asarray(M).reshape(-1, order="F") for M in matrices], axis=1)


def models_from_regressor(H, Xp, noise, **names) -> MatrixZonotope:
    """The matrix zonotope :math:`(X_+ - \\mathcal{M}) H^\\dagger`, which contains every
    coefficient matrix :math:`\\Theta` with :math:`X_+ = \\Theta H + E` for some
    :math:`E \\in \\mathcal{M}`
    ([alanwar2023datadriven], Lemma 1, eq. (23), whose proof uses only that :math:`H` has full
    row rank; checked here).

    ``H``: (rows, T), one column per transition; ``Xp``: (n, T); ``noise``: the
    :class:`~ddma.core.MatrixZonotope` :math:`\\mathcal{M}` of (n, T) error matrices.
    ``names``: ``name`` and ``rows`` of :func:`right_inverse`. No annotations are set."""
    H_inv = right_inverse(H, **names)
    return noise.reflect().minkowski_sum(np.asarray(Xp, float)).right_multiply(H_inv)


def constrained_models_from_regressor(
    H, Xp, noise, *, compress: bool = True, **names
) -> ConstrainedMatrixZonotope:
    """:func:`models_from_regressor` cut by the condition that :math:`X_+ - E` vanishes on the
    kernel of :math:`H` ([alanwar2023datadriven], Alg. 2, lines 2-6, eqs. (27)-(31)); the
    arguments are the same, ``compress`` as in :func:`consistent_models_constrained`. Raises
    ``ValueError`` when no error matrix in ``noise`` explains the data."""
    from scipy.linalg import null_space

    H = np.atleast_2d(np.asarray(H, float))
    Xp = np.asarray(Xp, float)
    n, T = Xp.shape
    H_inv = right_inverse(H, **names)
    K = null_space(H)  # (T, T - rows)
    if K.shape[1] != T - H.shape[0]:
        # badly scaled rows: the same kernel, with a rank that is clear of rounding
        K = null_space(H / np.linalg.norm(H, axis=1)[:, None])
    A = _columns([G @ K for G in noise.generators], n * K.shape[1])
    b = ((Xp - noise.center) @ K).reshape(-1, order="F")
    if compress or A.shape[1] == 0:  # without noise there is nothing to constrain, only to check
        A, b, residual = _compress(A, b)
        scale = max(1.0, float(np.abs(Xp).max()))
        if residual > 1e-8 * scale * max(1, T):
            raise ValueError(
                f"the data are inconsistent with the noise bound: no noise matrix in the bound "
                f"explains them (constraint residual {residual:.3g}); is the system in the "
                "assumed class and the noise inside its bound?"
            )
    N = ConstrainedMatrixZonotope(noise.center, noise.generators, A, b)
    if N.as_constrained_zonotope().is_empty():
        raise ValueError(
            "the data are inconsistent with the noise bound: no noise matrix in the bound "
            "explains them (the constraints have no solution with |beta| <= 1); is the system "
            "in the assumed class and the noise inside its bound? (With a bound below about "
            "1e-6 of the size of the data, rounding alone can cause this when the noise sits at "
            "its bound.)"
        )
    return N.reflect().minkowski_sum(Xp).right_multiply(H_inv)


# ----------------------------------------------------------------------------- model sets


def consistent_models(data, W, inputs=None, successors=None) -> MatrixZonotope:
    """The matrix zonotope :math:`\\mathcal{M}_\\Sigma = (X_+ - \\mathcal{M}_w)
    [X_-; U_-]^\\dagger` of ``(n_x, n_x + n_u)`` matrices that contains every
    :math:`[A\\ B]` consistent with the data and the noise bound ([alanwar2023datadriven],
    Lemma 1, eq. (23); Alg. 1, line 2).

    ``data``: a :class:`~ddma.core.TransitionData` or the states (rows; then ``inputs`` and
    ``successors`` too, see :func:`data_columns`); ``W``: the noise zonotope
    :math:`\\mathcal{Z}_w` (see :func:`noise_zonotope`). Raises ``ValueError`` when
    :math:`[X_-; U_-]` lacks full row rank (Lemma 1's condition). Generators: one per
    generator of :math:`\\mathcal{Z}_w` and data column (:math:`\\gamma_{Z_w} T`)."""
    Xm, Um, Xp = data_columns(data, inputs, successors)
    n, T = Xm.shape
    Zw = noise_zonotope(W, n)
    Mw = MatrixZonotope.from_zonotope_columns(Zw, T)
    out = models_from_regressor(np.vstack([Xm, Um]), Xp, Mw)
    out.annotations = {"algorithm": "1", "data_noise": _describe(Zw)}
    return out


def _compress(A, b, tol: float = RANK_RTOL):
    """Equivalent equality constraints with orthonormal rows: :math:`A \\beta = b` becomes
    :math:`V_r^\\top \\beta = S_r^{-1} U_r^\\top b` with the SVD :math:`A = U S V^\\top`
    truncated at rank r, relative to the largest singular value (so that the size of the noise
    bound does not matter to the linear programs) [elementary: the same solution set when b
    lies in the range of A; the part of b outside the range is returned as the residual, 0 up
    to rounding when the constraints are consistent]. The rows are the basis of this row space
    that a QR decomposition of :math:`V_r^\\top` with column pivoting gives (the first of equal
    pivots): orthonormal as well, and the same whichever :math:`V_r` the SVD returns."""
    if A.shape[0] == 0:
        return A, b, 0.0
    if not np.any(A):
        return np.zeros((0, A.shape[1])), np.zeros(0), float(np.linalg.norm(b))
    Uu, s, Vt = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(s > tol * s[0]))
    proj = Uu[:, :r].T @ b
    residual = float(np.linalg.norm(b - Uu[:, :r] @ proj))
    # equal singular values (independent noise of one size) leave V_r open up to a rotation, which
    # differs between processors, and an order reduction depends on the basis
    # the pivots of a QR decomposition (Cholesky of V' V, whose diagonal is ``size``); the first of
    # (nearly) equal ones, as ties are common
    V, L, picked = Vt[:r], np.zeros((r, Vt.shape[1])), []
    size = np.sum(V**2, axis=0)
    for k in range(r):
        j = int(np.argmax(size >= (1 - 1e-9) * size.max()))
        L[k] = (V[:, j] @ V - L[:k, j] @ L[:k]) / np.sqrt(size[j])
        size = size - L[k] ** 2
        picked.append(j)
        size[picked] = 0.0
    Q, R = np.linalg.qr(V[:, picked])
    Q = Q * np.where(np.diag(R) < 0, -1.0, 1.0)
    return Q.T @ V, Q.T @ (proj / s[:r]), residual


def consistent_models_constrained(
    data, W, inputs=None, successors=None, *, compress: bool = True
) -> ConstrainedMatrixZonotope:
    """The constrained matrix zonotope :math:`\\mathcal{N}_\\Sigma = (X_+ - \\mathcal{N}_w)
    [X_-; U_-]^\\dagger` ([alanwar2023datadriven], Alg. 2, lines 2-6; eqs. (27)-(31)), where
    :math:`\\mathcal{N}_w` is the noise matrix zonotope :math:`\\mathcal{M}_w` with the
    constraints :math:`\\sum_i \\beta_i G^{(i)}_{M_w} K = (X_+ - C_{M_w}) K`, :math:`K` a
    basis of the kernel of :math:`[X_-; U_-]` (``scipy.linalg.null_space``): only noise
    matrices :math:`W_-` with :math:`(X_+ - W_-) K = 0` are explained by some model (Thm. 2's
    proof, eqs. (29)-(30), by the Fredholm alternative).

    It has the centre and generators of :func:`consistent_models` and constraints on the
    same factors, so it is a subset. With ``compress`` (default) the vectorised constraints
    are replaced by an equivalent set with independent rows (:func:`_compress`; the source
    keeps all :math:`n_x (T - n_x - n_u)` rows, most of them redundant). Raises
    ``ValueError`` when the data are inconsistent with the noise bound (no noise matrix in
    :math:`\\mathcal{M}_w` explains them: then the system is not linear, or the noise left
    :math:`\\mathcal{Z}_w`), found by the compression's residual or by one linear program
    (:meth:`~ddma.core.ConstrainedMatrixZonotope.is_empty`)."""
    Xm, Um, Xp = data_columns(data, inputs, successors)
    n, T = Xm.shape
    Zw = noise_zonotope(W, n)
    Mw = MatrixZonotope.from_zonotope_columns(Zw, T)
    out = constrained_models_from_regressor(np.vstack([Xm, Um]), Xp, Mw, compress=compress)
    out.annotations = {"algorithm": "2", "data_noise": _describe(Zw)}
    return out


def with_side_information(models, Q, Y, R) -> ConstrainedMatrixZonotope:
    """Add the side information :math:`|\\bar Q [A\\ B] - \\bar Y| \\le \\bar R`
    (elementwise, eq. (32)) to a (constrained) matrix zonotope of models
    ([alanwar2023datadriven], Alg. 3, lines 7-14, Thm. 3's proof, eqs. (33)-(36)).

    ``Q`` is :math:`(n_s, n_x)`, ``Y`` and ``R`` are :math:`(n_s, n_x + n_u)`, ``R >= 0``.
    For every entry with :math:`\\bar R_{ij} > 0` a new factor :math:`D_{ij} \\in [-1, 1]`
    with a zero generator is added, and the constraints
    :math:`\\sum_i \\beta_i \\bar Q G^{(i)} - \\sum_{ij} D_{ij} \\bar R_{ij} E_{ij} = \\bar Y -
    \\bar Q C` (one per entry of the :math:`n_s \\times (n_x + n_u)` matrix; :math:`E_{ij}`
    the unit matrix). Entries with :math:`\\bar R_{ij} = 0` need no factor (the source adds
    one with a zero column; the set is the same [elementary]). Every model of ``models``
    that meets the side information lies in the result, so a true model meeting it stays in
    (Thm. 3). The result's ``annotations`` list the side information (all of it when this
    function is applied several times), so that :func:`reachable_sets` states it in its
    guarantee. Raises ``ValueError`` when no model meets it."""
    N = models
    C = N.center
    n, nz = C.shape
    Q = np.atleast_2d(np.asarray(Q, float))
    Y = np.atleast_2d(np.asarray(Y, float))
    R = np.atleast_2d(np.asarray(R, float))
    ns = Q.shape[0]
    if Q.shape != (ns, n) or Y.shape != (ns, nz) or R.shape != (ns, nz):
        raise ValueError(
            f"Q must be (n_s, {n}), Y and R (n_s, {nz}); got {Q.shape}, {Y.shape}, {R.shape}"
        )
    if np.any(R < 0):
        raise ValueError("R must be elementwise non-negative")
    # columns of the new constraints for the old factors: vec(Q G_i)
    A_side = _columns([Q @ G for G in N.generators], ns * nz)
    idx = np.flatnonzero(R.reshape(-1, order="F") > 0)
    D = np.zeros((ns * nz, idx.size))
    D[idx, np.arange(idx.size)] = -R.reshape(-1, order="F")[idx]
    k_old = N.n_constraints
    A_new = np.hstack([A_side, D])
    b_new = (Y - Q @ C).reshape(-1, order="F")
    # rows scaled to largest entry 1 (the same constraints), for the linear programs
    size = np.abs(A_new).max(axis=1, initial=0.0)
    zero = size == 0  # 0 = b: met by every model (up to rounding) or by none
    if np.any(np.abs(b_new[zero]) > 1e-8 * max(1.0, float(np.abs(Y).max()))):
        raise ValueError(_NO_MODEL)
    A_new = A_new[~zero] / size[~zero, None]
    b_new = b_new[~zero] / size[~zero]
    A = np.vstack([np.hstack([N.A, np.zeros((k_old, idx.size))]), A_new])
    b = np.concatenate([N.b, b_new])
    G = np.concatenate([N.generators, np.zeros((idx.size, n, nz))], axis=0)
    out = ConstrainedMatrixZonotope(C, G, A, b)
    if out.is_empty():
        raise ValueError(_NO_MODEL)
    # read by reachable_sets for the guarantee (Alg. 3 and the side-information assumption)
    old = copy.deepcopy(N.annotations)
    known = old.pop("side_information", [])
    new = {"Q": Q.tolist(), "Y": Y.tolist(), "R": R.tolist()}
    out.annotations = {**old, "algorithm": "3", "side_information": [*known, new]}
    return out


# ----------------------------------------------------------------------------- reachability


@dataclass
class DataDrivenReach:
    """Reachable sets computed from data ([alanwar2023datadriven], Algs. 1-3).

    - ``sets``: :math:`\\mathcal{R}_0 = \\mathcal{X}_0, \\mathcal{R}_1, \\dots,
      \\mathcal{R}_N` (zonotopes for Alg. 1, constrained zonotopes for Algs. 2-3);
    - ``models``: the set of models used (:math:`\\mathcal{M}_\\Sigma`,
      :math:`\\mathcal{N}_\\Sigma` or :math:`\\mathcal{N}_s`);
    - ``guarantee``: :class:`~ddma.core.ReachSetInclusion` up to ``N`` (Thms. 1-3, R-0088);
    - ``info``: settings (reduction order and method, times).
    """

    sets: list
    models: Any
    guarantee: Any = None
    info: dict = field(default_factory=dict)

    @property
    def steps(self) -> int:
        """The horizon N."""
        return len(self.sets) - 1

    def interval_hulls(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` of shape ``(N + 1, n_x)``: the interval hull of each set (the
        source's int(R_k)); exact for zonotopes, from linear programs for constrained
        zonotopes."""
        boxes = [S.box_hull() for S in self.sets]
        return np.array([b.lo for b in boxes]), np.array([b.hi for b in boxes])

    def output_bounds(self, C, D=None, U=None):
        """Box bounds ``(lo, hi)`` of :math:`y_k = C x_k + D u_k` for :math:`x_k \\in
        \\mathcal{R}_k` (and :math:`u_k \\in U`, a set per step or one for all), per step:
        the support functions of :math:`C \\mathcal{R}_k` (and :math:`D U_k`) in the
        directions :math:`\\pm e_i` [elementary]."""
        C = np.atleast_2d(np.asarray(C, float))
        p = C.shape[0]
        lo = np.empty((len(self.sets), p))
        hi = np.empty((len(self.sets), p))
        dirs = np.vstack([C, -C])
        for k, S in enumerate(self.sets):
            h = S.support(dirs)
            hi[k], lo[k] = h[:p], -h[p:]
            if D is not None and np.any(np.asarray(D) != 0):
                Uk = _input_set(U, k)
                Dm = np.atleast_2d(np.asarray(D, float))
                hu = Uk.support(np.vstack([Dm, -Dm]))
                hi[k] += hu[:p]
                lo[k] -= hu[p:]
        return lo, hi


def _input_set(U, k: int):
    """The input set of step ``k``: ``U`` itself, or its entry ``k`` when ``U`` is a list."""
    if isinstance(U, tuple):
        raise ValueError("give U as one set, or as a list with one set per step (not a tuple)")
    if isinstance(U, list):
        if k >= len(U):
            raise ValueError(f"U lists {len(U)} input sets, but step {k} needs one too")
        U = U[k]
    if isinstance(U, Box):
        return Zonotope.from_box(U)
    if isinstance(U, (Zonotope, ConstrainedZonotope)):
        return U
    return Zonotope(np.asarray(U, float).reshape(-1))


def _as_set(S):
    if isinstance(S, Box):
        return Zonotope.from_box(S)
    if isinstance(S, (Zonotope, ConstrainedZonotope)):
        return S
    return Zonotope(np.asarray(S, float).reshape(-1))


def _reduce(S, order, method, max_constraints=None):
    if order is None:
        return S
    if isinstance(S, ConstrainedZonotope):
        if S.n_constraints == 0:
            return Zonotope(S.center, S.generators).reduce(order, method=method).to_constrained()
        return S.reduce(order, method=method, max_constraints=max_constraints)
    return S.reduce(order, method=method)


def reach_step(models, R, U, W, *, order=None, method: str = "girard", max_constraints=None):
    """One step :math:`\\mathcal{M} (\\mathcal{R} \\times \\mathcal{U}) + \\mathcal{Z}_w`
    ([alanwar2023datadriven], Alg. 1 line 4; Alg. 2 line 8; Alg. 3 line 16), reduced to
    ``order`` when given (see :func:`reachable_sets`). ``R`` and ``U``: zonotopes,
    constrained zonotopes, boxes or points; ``W``: :math:`\\mathcal{Z}_w`."""
    n = models.shape[0]
    Zw = noise_zonotope(W, n)
    R, Uk = _as_set(R), _input_set(U, 0)
    if models.n_constraints > 0:
        R = R.to_constrained() if isinstance(R, Zonotope) else R
        Uk = Uk.to_constrained() if isinstance(Uk, Zonotope) else Uk
    nxt = models.times(R.cartesian_product(Uk)).minkowski_sum(Zw)
    if _is_empty(nxt):
        raise ValueError(
            "the next set is empty: the set of models, the state set or the input set is empty"
        )
    out = _reduce(nxt, order, method, max_constraints)
    # a reduction returns a superset; if rounding made it empty, keep the unreduced set
    return nxt if _is_empty(out) else out


def _is_empty(S) -> bool:
    return isinstance(S, ConstrainedZonotope) and S.is_empty()


def reach_guarantee(models, steps: int, W, algorithm: str) -> Guarantee:
    """The guarantee of :func:`reachable_sets`: :class:`~ddma.core.ReachSetInclusion` up to
    ``steps``, under the assumptions of Thms. 1-3 (linear system, noise in
    :math:`\\mathcal{Z}_w`, full row rank checked when the models were built, side
    information true when used). The noise bound on the data and the side information are read
    from the annotations of ``models``. When the data bound differs from ``W`` the two are
    separate assumptions; when ``models`` was not built by this module, that it contains the
    true model is itself an assumption."""
    notes = models.annotations
    data_noise = notes.get("data_noise")
    same = data_noise == _describe(W)
    theorem = {
        "1": "Lemma 1, Thm. 1", "2": "Thm. 2", "3": "Thm. 3",
        "P3": "Prop. 3", "P4": "Prop. 4",
    }[algorithm]  # fmt: skip
    measured = notes.get("measurement")
    system = "eq. (22)" if measured is None else "eq. (37)"
    assumptions = [
        Assumption(
            name="linear_system",
            statement="x(k+1) = A_tr x(k) + B_tr u(k) + w(k) with unknown A_tr, B_tr, for the "
            f"data and for the analysis ({system})",
            certified=False,
            source=Citation(SOURCE, system),
        ),
        Assumption(
            name="disturbance_bounds",
            statement="w(k) in Z_w for every step of "
            + ("the data and of the analysis" if same else "the analysis"),
            parameters=_describe(W),
            source=Citation(SOURCE, "Sec. II-B"),
        ),
    ]
    if data_noise is None:
        assumptions.append(
            Assumption(
                name="model_set",
                statement="the given set of models contains [A_tr B_tr] (it was not built from "
                "data by ddma)",
                certified=False,
                source=Citation(SOURCE, "Lemma 1"),
            )
        )
    elif not same:
        assumptions.append(
            Assumption(
                name="data_disturbance_bounds",
                statement="w(k) in this zonotope for every step of the data (the bound the set "
                "of models was built with)",
                parameters=copy.deepcopy(data_noise),
                source=Citation(SOURCE, "Sec. II-B"),
            )
        )
    if measured is not None:
        assumptions.append(
            Assumption(
                name="measurement_noise_term",
                statement="the data are y(k) = x(k) + v(k), and O = V_+ - A_tr V_- (its columns "
                "v(k+1) - A_tr v(k)) lies in this set (Assumption 1)",
                parameters=copy.deepcopy({k: v for k, v in measured.items() if k != "proposition"}),
                source=Citation(SOURCE, "Assumption 1"),
            )
        )
    for side in notes.get("side_information", []):
        assumptions.append(
            Assumption(
                name="side_information",
                statement="|Q [A_tr B_tr] - Y| <= R elementwise (eq. (32))",
                certified=False,
                parameters=copy.deepcopy(side),
                source=Citation(SOURCE, "eq. (32)"),
            )
        )
    sources = [Citation(SOURCE, theorem), Citation(SOURCE, "Prop. 2 (product enclosure)")]
    regressor = "[X_-; U_-]"
    name = f"Algorithm {algorithm}"
    if measured is not None:
        proposition = f"Prop. {measured['proposition']}"
        regressor = "[Y_-; U_-]"
        if theorem == proposition:
            name = proposition
        else:  # side information on top (Alg. 3)
            sources.insert(0, Citation(SOURCE, proposition))
            name = f"{proposition} and Algorithm {algorithm}"
    return Guarantee(
        ReachSetInclusion(horizon=int(steps)),
        assumptions=tuple(assumptions),
        sources=tuple(sources),
        results=("R-0088",) if measured is None else ("R-0088", "R-0093"),
        note=f"{name} of {SOURCE}; "
        + ("" if data_noise is None else f"{regressor} has full row rank (checked); ")
        + "floating point, not outward-rounded",
    )


def reachable_sets(
    models,
    X0,
    U,
    W,
    steps: int,
    *,
    order=None,
    method: str = "girard",
    max_constraints=None,
    algorithm: str | None = None,
) -> DataDrivenReach:
    """:math:`\\mathcal{R}_0 = \\mathcal{X}_0`, :math:`\\mathcal{R}_{k+1} = \\mathcal{M}
    (\\mathcal{R}_k \\times \\mathcal{U}_k) + \\mathcal{Z}_w` for ``k < steps``
    ([alanwar2023datadriven], Alg. 1 line 4 with a matrix zonotope, Alg. 2 line 8 and Alg. 3
    line 16 with a constrained one; the product is Prop. 2,
    :meth:`ddma.core.ConstrainedMatrixZonotope.times`).

    - ``models``: from :func:`consistent_models`, :func:`consistent_models_constrained` or
      :func:`with_side_information`;
    - ``X0``: a zonotope, constrained zonotope or bounded box; ``U``: one input set for
      every step or a list of sets :math:`\\mathcal{U}_k` (zonotopes, boxes or points), at
      least one per step;
      ``W``: :math:`\\mathcal{Z}_w` (see :func:`noise_zonotope`);
    - ``order``: reduce every :math:`\\mathcal{R}_{k+1}` to this order with ``method``
      (:meth:`ddma.core.Zonotope.reduce`, :meth:`ddma.core.ConstrainedZonotope.reduce`; a
      superset, so the guarantee is kept); ``None`` keeps every generator (their number
      grows by a factor of about the number of model generators per step);
      ``max_constraints``: passed to the constrained reduction;
    - ``algorithm``: "1", "2" or "3" for the guarantee's source (default: "3" for the
      result of :func:`with_side_information`, else "1" for a matrix zonotope and "2" for a
      constrained one; "P3" and "P4" for the model sets of Props. 3 and 4,
      :mod:`ddma.methods.matrix_zonotope_measurement_noise`).
    """
    import time

    n = models.shape[0]
    Zw = noise_zonotope(W, n)
    if int(steps) < 0:
        raise ValueError("steps must be >= 0")
    constrained = models.n_constraints > 0
    if algorithm is None:
        algorithm = models.annotations.get("algorithm", "2" if constrained else "1")
    R = _as_set(X0)
    if constrained and isinstance(R, Zonotope):
        R = R.to_constrained()
    sets = [R]
    t0 = time.perf_counter()
    for k in range(int(steps)):
        sets.append(
            reach_step(
                models, sets[-1], _input_set(U, k), Zw,
                order=order, method=method, max_constraints=max_constraints,
            )
        )  # fmt: skip
    elapsed = time.perf_counter() - t0
    g = reach_guarantee(models, steps, Zw, algorithm)
    return DataDrivenReach(
        sets,
        models,
        guarantee=g,
        info={"order": order, "method": method, "algorithm": algorithm, "seconds": elapsed},
    )


# ----------------------------------------------------------------------------- oracle


class MatrixZonotopeOracle:
    """The one-step map of Alg. 1 as a successor oracle (:mod:`ddma.core.bound.oracles`): the box
    image of a cell :math:`[\\underline x, \\overline x]` under the input point :math:`u` is
    the interval hull of the Prop. 2 enclosure of :math:`\\mathcal{M}_\\Sigma (\\langle c,
    \\mathrm{diag}(r) \\rangle \\times
    \\{u\\}) + \\mathcal{Z}_w` (Thm. 1 with N = 1 and :math:`\\mathcal{X}_0` the
    cell, R-0088), computed for all cells at once from the closed form of the product's hull
    [elementary: the hull of the zonotope of Prop. 2 without constraints has radius
    :math:`\\sum_i |G_i z_c| + |C_x| r + \\sum_i |G_{i,x}| r + \\mathrm{rad}(\\mathcal{Z}_w)`,
    :math:`z_c = (c, u)`, :math:`G_{i,x}` the state columns of :math:`G_i`].

    With ``order`` set, :meth:`set_image` also returns the zonotopes themselves (reduced to
    that order), so that :func:`ddma.core.build_oracle_abstraction` with ``use_sets=True``
    keeps only the cells they meet."""

    name = "matrix_zonotope"
    sources = (Citation(SOURCE, "Lemma 1, Thm. 1, Alg. 1"),)

    def __init__(self, models: MatrixZonotope, W, *, order=None, method: str = "girard"):
        if models.n_constraints:
            raise ValueError("the oracle takes a matrix zonotope without constraints (Alg. 1)")
        self.models = models
        n = models.shape[0]
        self.W = noise_zonotope(W, n)
        self.n = n
        self.order = order
        self.method = method

    def box_image(self, lo, hi, u):
        """Interval hulls ``(ylo, yhi)`` of the one-step sets of the cells (k, n) under the
        input points (k, m)."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        u = np.asarray(u, float).reshape(lo.shape[0], -1)
        c, r = (lo + hi) / 2, (hi - lo) / 2
        z = np.hstack([c, u])
        M = self.models
        Cm, G = M.center, M.generators  # (n, n+m), (q, n, n+m)
        n = self.n
        mid = z @ Cm.T
        rad = r @ np.abs(Cm[:, :n]).T
        if G.shape[0]:
            rad = rad + np.abs(np.einsum("qij,kj->kqi", G, z)).sum(axis=1)
            rad = rad + r @ np.abs(G[:, :, :n]).sum(axis=0).T
        mid = mid + self.W.center
        rad = rad + np.abs(self.W.generators).sum(axis=1)
        return mid - rad, mid + rad

    def set_image(self, lo, hi, u):
        """:meth:`box_image` plus, per row, the one-step zonotope (reduced to ``order``)."""
        ylo, yhi = self.box_image(lo, hi, u)
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        u = np.asarray(u, float).reshape(lo.shape[0], -1)
        sets = []
        for k in range(lo.shape[0]):
            cell = Zonotope.from_box(Box(lo[k], hi[k]))
            Z = self.models.times(cell.cartesian_product(Zonotope(u[k]))).minkowski_sum(self.W)
            if self.order is not None:
                Z = Z.reduce(self.order, method=self.method)
            sets.append([Z])
        return ylo, yhi, sets

    def assumption(self) -> Assumption:
        """Linear system with noise in :math:`\\mathcal{Z}_w` (eq. (22)); the data had full
        row rank (checked when the models were built)."""
        return _oracle_assumption(self.models, self.W, "M_Sigma", "Lemma 1, Thm. 1")


def _oracle_assumption(models, W, name: str, theorem: str, results=("R-0088",)) -> Assumption:
    """What a one-step box computed with ``models`` rests on: the linear system, the noise
    bounds of the data and of the transitions, and whatever else the annotations of ``models``
    list (side information, the bound on the measurement term). Models that carry no
    annotations were not built from data by ddma: that they contain the true one is then
    itself assumed, as in :func:`reach_guarantee`."""
    notes = models.annotations
    noise = notes.get("data_noise")
    measured = notes.get("measurement")
    side = notes.get("side_information")
    equation = "eq. (22)" if measured is None else "eq. (37)"
    statement = (
        "x+ = A_tr x + B_tr u + w with unknown A_tr, B_tr and w in Z_w, for the "
        "data (there with the bound 'data_noise' when given) and for every transition the "
        f"abstraction covers ({equation}); "
    )
    if noise is None:
        statement += "the given set of models contains [A_tr B_tr] (not built from data by ddma)"
    elif measured is None:
        statement += (
            f"the models {name} were built from such data with [X_-; U_-] of full row rank "
            "(Lemma 1)"
        )
    else:
        statement += (
            "the data are y = x + v, and the measurement term V_+ - A_tr V_- (columns "
            "v(k+1) - A_tr v(k)) lies in the set 'measurement' (Assumption 1); the models were "
            "built from them with [Y_-; U_-] of full row rank"
        )
        theorem = f"Prop. {measured['proposition']}"
        results = tuple(dict.fromkeys((*results, "R-0093")))
    if side:
        statement += "; |Q [A_tr B_tr] - Y| <= R for the side information (eq. (32))"
    return Assumption(
        name="linear_system_noise_bound",
        statement=statement,
        parameters={
            "w_center": W.center.tolist(),
            "w_generators": W.generators.tolist(),
            **({} if noise in (None, _describe(W)) else {"data_noise": noise}),
            **({} if not side else {"side_information": copy.deepcopy(side)}),
            **({} if measured is None else {"measurement": copy.deepcopy(measured)}),
        },
        certified=False,
        source=Citation(SOURCE, f"{equation}, {theorem}"),
        results=results,
    )


class ConstrainedMatrixZonotopeOracle:
    """The one-step map of Alg. 2 (or Alg. 3) as a successor oracle
    (:mod:`ddma.core.bound.oracles`): a box that contains :math:`\\{X (x, u) + w : X \\in
    \\mathcal{N}, |x - c| \\le r, w \\in \\mathcal{Z}_w\\}`, hence every successor of the cell
    (Thm. 2 with N = 1 and :math:`\\mathcal{X}_0` the cell, R-0088; the box is R-0093).

    The upper corner of the box is, in coordinate l,

    .. math:: h_l(c, u) + \\sum_{j \\le n_x} m_{lj} r_j + c_{w,l} + \\sum_j |g_{w,j,l}|,
              \\qquad h_l(z) = \\max_{X \\in \\mathcal{N}} (X z)_l, \\quad
              m_{lj} = \\max_{X \\in \\mathcal{N}} |X_{lj}|,

    and the lower corner likewise [elementary: :math:`X (x, u) = X (c, u) + X_x (x - c)`,
    each term at its largest]. With these exact values it is not larger than the interval hull of
    the Prop. 2 enclosure, which has :math:`|C_{lj}| + \\sum_i \\bar a_i |G_{i,lj}| \\ge
    m_{lj}` in the second term (:math:`\\bar a_i = \\max |\\beta_i|`), and it needs no factor
    bounds, which take two linear programs per model generator.

    Solving a linear program for :math:`h_l` at every cell and input would be slow, so it is
    solved at ``nodes`` points per axis of the box ``[z_lo, z_hi]`` and interpolated
    multilinearly: :math:`h_l` is a maximum of linear functions, hence convex, and the
    interpolated value is an upper bound [elementary: Jensen's inequality for the weights of
    the interpolation]. So the box returned can be larger than the Prop. 2 hull where
    :math:`(c, u)` is not a node. More ``nodes`` cost more linear programs (:math:`2 n_x` times
    ``nodes`` to the power :math:`n_x + n_u`, plus :math:`2 n_x^2` for :math:`m`); a grid that
    contains the old nodes (3, 5, 9, ...) never gives larger boxes.

    Each linear program is replaced by the bound of its dual solution (:meth:`_upper`), so the
    solver's tolerance cannot make a box too small."""

    name = "constrained_matrix_zonotope"
    sources = (Citation(SOURCE, "Alg. 2, Thm. 2, Prop. 2"),)

    def __init__(self, models: ConstrainedMatrixZonotope, W, z_lo, z_hi, *, nodes: int = 3):
        from scipy.linalg import null_space

        self.models = models
        n, nz = models.shape
        self.W = noise_zonotope(W, n)
        self.n = n
        self.z_lo = np.asarray(z_lo, float).reshape(-1)
        self.z_hi = np.asarray(z_hi, float).reshape(-1)
        if self.z_lo.size != nz or self.z_hi.size != nz or np.any(self.z_lo > self.z_hi):
            raise ValueError(f"z_lo <= z_hi must bound the {nz} states and inputs")
        if int(nodes) < 2:
            raise ValueError("nodes must be at least 2")
        A, b, q = models.A, models.b, models.n_generators
        # the factors that meet the constraints: beta0 + K theta, |beta| <= 1
        self._beta0 = np.linalg.lstsq(A, b, rcond=None)[0] if len(A) else np.zeros(q)
        self._K = null_space(A) if len(A) else np.eye(q)
        G = models.generators
        # an axis of zero width needs one node only
        self._axes = [
            np.linspace(a, c, int(nodes)) if c > a else np.array([a])
            for a, c in zip(self.z_lo, self.z_hi)
        ]
        shape = tuple(len(a) for a in self._axes)
        Z = np.stack(np.meshgrid(*self._axes, indexing="ij"), axis=-1).reshape(-1, nz)
        # spread of N z around C z: upper bounds of +-(sum beta_i G_i z)_l at the nodes
        g = np.einsum("qlj,kj->klq", G, Z)
        up = np.array([[self._upper(gl) for gl in gk] for gk in g]).reshape(shape + (n,))
        dn = np.array([[self._upper(-gl) for gl in gk] for gk in g]).reshape(shape + (n,))
        self._up, self._dn = up, dn
        # m_lj = max |X_lj| over the models, for the state columns
        C = models.center
        self._radius = np.array(
            [
                [
                    max(C[i, j] + self._upper(G[:, i, j]), -C[i, j] + self._upper(-G[:, i, j]))
                    for j in range(n)
                ]
                for i in range(n)
            ]
        )

    def _upper(self, g) -> float:
        """An upper bound of :math:`\\max g^\\top \\beta` over the constrained factors, equal
        to it up to the solver's tolerance. For any vector :math:`\\rho` with
        :math:`K^\\top (g - \\rho) = 0`, :math:`g^\\top \\beta = \\rho^\\top \\beta + (g -
        \\rho)^\\top \\beta_0 \\le \\|\\rho\\|_1 + (g - \\rho)^\\top \\beta_0` [elementary: weak
        duality]; :math:`\\rho` is the dual solution of the linear program, projected onto
        that condition."""
        from scipy.optimize import linprog

        g = np.asarray(g, float)
        size = float(np.abs(g).max(initial=0.0))
        if size == 0.0:
            return 0.0
        K, beta0 = self._K, self._beta0
        rho = g / size
        if K.shape[1] == 0:
            return float(g @ beta0)
        if len(self.models.A):
            res = linprog(
                -(K.T @ rho),
                A_ub=np.vstack([K, -K]),
                b_ub=np.concatenate([1 - beta0, 1 + beta0]),
                bounds=(None, None),
                method="highs",
            )
            if res.status == 0:
                lam = -np.asarray(res.ineqlin.marginals)
                r = lam[: len(rho)] - lam[len(rho) :]
                r = r + K @ (K.T @ (rho - r))
                best = np.abs(r).sum() + (rho - r) @ beta0
                return size * float(min(best, np.abs(rho).sum()))
        return size * float(np.abs(rho).sum())

    def _interpolate(self, values, z):
        """Multilinear interpolation of node values (nodes..., n) at the points (k, nz)."""
        k, nz = z.shape
        index, weight = [], []
        for j, axis in enumerate(self._axes):
            if len(axis) == 1:
                index.append((np.zeros(k, int), np.zeros(k, int)))
                weight.append((np.ones(k), np.zeros(k)))
                continue
            i = np.clip(np.searchsorted(axis, z[:, j], side="right") - 1, 0, len(axis) - 2)
            t = np.clip((z[:, j] - axis[i]) / (axis[i + 1] - axis[i]), 0.0, 1.0)
            index.append((i, i + 1))
            weight.append((1 - t, t))
        out = np.zeros((k, values.shape[-1]))
        for corner in np.ndindex(*(2 if len(a) > 1 else 1 for a in self._axes)):
            w = np.ones(k)
            for j, c in enumerate(corner):
                w = w * weight[j][c]
            out += w[:, None] * values[tuple(index[j][c] for j, c in enumerate(corner))]
        return out

    def box_image(self, lo, hi, u):
        """Boxes ``(ylo, yhi)`` that contain the one-step sets of the cells (k, n) under the
        input points (k, m). The cell centres and inputs must lie in ``[z_lo, z_hi]``."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        u = np.asarray(u, float).reshape(lo.shape[0], -1)
        r = (hi - lo) / 2
        z = np.hstack([(lo + hi) / 2, u])
        tol = 1e-12 * np.maximum(1.0, np.maximum(np.abs(self.z_lo), np.abs(self.z_hi)))
        if np.any(z < self.z_lo - tol) or np.any(z > self.z_hi + tol):
            raise ValueError("a cell centre or an input lies outside the box [z_lo, z_hi]")
        mid = z @ self.models.center.T + self.W.center
        rad = r @ self._radius.T + np.abs(self.W.generators).sum(axis=1)
        return mid - self._interpolate(self._dn, z) - rad, mid + self._interpolate(
            self._up, z
        ) + rad

    def assumption(self) -> Assumption:
        """Linear system with noise in :math:`\\mathcal{Z}_w` (eq. (22)), and the side
        information when the models use it; the data had full row rank (checked when the
        models were built)."""
        return _oracle_assumption(
            self.models, self.W, "N_Sigma", "Thm. 2", results=("R-0088", "R-0093")
        )
