"""Model reduction that keeps a positive system positive (Reis and Virnik 2009).

A linear system is *positive* when non-negative inputs and non-negative first states give
non-negative states and outputs (levels, concentrations, numbers of animals). Balanced
truncation (:mod:`ddma.methods.reduction`) mixes the states, so its reduced model is in general
not positive. Reis and Virnik ([reis2009positivity]) replace the two Lyapunov equations by
inequalities with **diagonal** solutions :math:`P, Q`: then nothing is mixed, the states with
the smallest :math:`\\sigma_i = \\sqrt{p_i q_i}` are removed, and the reduced model

- is again positive and stable,
- has :math:`\\|G - G_r\\|_\\infty \\le 2 \\sum_{\\text{removed}} \\sigma_i` (Thms. 3.2 and 3.3).

Two variants: ``"truncation"`` drops the removed states (eq. (3.8)), ``"singular_perturbation"``
puts them at their equilibrium (eqs. (3.9) and (3.17)), which keeps the gain for constant inputs.

What ddma adds (theory register R-0168):

- the bound holds for every set of removed states, not only for the smallest
  :math:`\\sigma_i` (item 1, own short proof);
- a bound on the output error at every time, needed for the relation between the two systems
  (item 2; for the energy of the error of truncation in continuous time it is Theorem 3 of
  Leiter and Zelazo, [leiter2026reduction]). With :math:`\\Delta = G(0) - G_t(0) \\ge 0`,
  the gap of the gains of the full and the *truncated* model for constant inputs
  (:math:`G(1) - G_t(1)` in discrete time), the error of truncation is at most
  :math:`\\Delta` per unit input, which is reached in the limit, and has a known sign;
- descriptor systems :math:`M \\dot x = A x + B u` (item 3). The inequalities (4.1) of the source
  have no solution for some systems its Theorem 4.1 covers (item 4), already when one state is
  copied by an algebraic equation. ddma first writes the finite part as an ordinary positive
  system of order :math:`\\operatorname{rank} P_r` (:func:`positive_form`), for which the ordinary
  theorems hold, and keeps the polynomial part.

Floating point is not certified: the inequalities are repaired after the solver with a strict
solution known in closed form, so they hold up to rounding, and every guarantee lists rounding
as an uncertified assumption.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation, SameInput
from ..core.system.descriptor import LinearDescriptorSystem
from ..core.system.statespace import (
    LinearSystem,
    _FeedthroughOutput,
    _LinearOutput,
    identity_output,
)
from ..core.system.timedomain import is_continuous_time
from .reduction import PeakErrorBound, _box, _check_plain

__all__ = [
    "PositiveForm",
    "PositiveReduction",
    "diagonal_gramian",
    "is_positive_system",
    "positive_balanced_truncation",
    "positive_form",
]

SOURCE = "reis2009positivity"
VARIANTS = ("truncation", "singular_perturbation")

#: relative size of a singular value above which it counts as non-zero, and below which (times
#: the number of states) it counts as rounding; between the two :func:`positive_form` raises
RANK, ZERO = 1e-10, 1e-14
UNDECIDED = "finite and infinite part cannot be told apart in floating point"


# ----------------------------------------------------------------------------- positivity


def is_positive_system(system) -> bool:
    """Whether a :class:`ddma.core.LinearSystem` is positive ([reis2009positivity], Thm. 2.2):
    :math:`B, C, D \\ge 0` and :math:`A \\ge 0` (discrete time) or :math:`A` non-negative outside
    its diagonal (continuous time). The entries are compared with 0 exactly."""
    _check_plain(system)
    A = system.A
    if is_continuous_time(system.time):
        A = A - np.diag(np.diag(A))
    return all(bool(np.all(M >= 0)) for M in (A, system.B, system.C, system.D))


def _loss(A, ct: bool) -> np.ndarray:
    """:math:`-A` (continuous time) or :math:`I - A` (discrete time): a nonsingular M-matrix
    exactly when the positive system is stable."""
    return -A if ct else np.eye(len(A)) - A


def _levels(A, ct: bool) -> tuple[np.ndarray, np.ndarray]:
    """:math:`v, w > 0` with :math:`K v = 1`, :math:`K^\\top w = 1`, :math:`K` =
    :func:`_loss`. They exist, positive, exactly when the positive system is stable
    (M-matrix); raises otherwise."""
    K = _loss(A, ct)
    one = np.ones(len(A))
    try:
        v, w = np.linalg.solve(K, one), np.linalg.solve(K.T, one)
    except np.linalg.LinAlgError:
        v = w = -one
    ok = np.all(np.isfinite(v)) and np.all(np.isfinite(w)) and v.min() > 0 and w.min() > 0
    if not ok or np.min(K @ v) < 0.5 or np.min(K.T @ w) < 0.5:
        raise ValueError("the system is not asymptotically stable (or too close to the border)")
    return v, w


# ----------------------------------------------------------------------------- descriptor part


@dataclass(frozen=True, eq=False)
class PositiveForm:
    """A positive system split into its finite and its polynomial part (:func:`positive_form`).

    - ``source``: the system it came from;
    - ``finite``: an ordinary positive :class:`ddma.core.LinearSystem` whose feedthrough is
      :math:`P_0`; its order is the rank of :math:`P_r`;
    - ``polynomial``: the matrices :math:`P_0, P_1, \\dots` of the polynomial part
      :math:`P(s) = \\sum_k P_k s^k` of the transfer function, without zero matrices at the end;
    - ``index``: the index of the pair :math:`(M, A)` (0 for an ordinary system);
    - ``projector``: :math:`P_r = V W^\\top`, the projector on the finite part
      ([reis2009positivity], eq. (2.3)); ``V``, ``W`` :math:`\\ge 0` with :math:`W^\\top V = I`.
      The finite part of the state is :math:`P_r x = V x_f`.
    """

    source: Any
    finite: LinearSystem
    polynomial: tuple
    index: int
    projector: np.ndarray
    V: np.ndarray
    W: np.ndarray

    @property
    def degree(self) -> int:
        """Degree of the polynomial part (0: the output needs no derivative of the input and no
        future input)."""
        return len(self.polynomial) - 1

    def transfer(self, s: complex) -> np.ndarray:
        """The transfer function at ``s``."""
        return _transfer(self.finite, s) + _poly(self.polynomial, s)


def _poly(coefficients, s) -> np.ndarray:
    """The terms of degree 1 and more (degree 0 is the feedthrough of the finite part)."""
    out = np.zeros_like(coefficients[0], dtype=complex)
    for k, Pk in enumerate(coefficients[1:], start=1):
        out = out + Pk * s**k
    return out


def _transfer(system: LinearSystem, s) -> np.ndarray:
    n = system.A.shape[0]
    return system.C @ np.linalg.solve(s * np.eye(n) - system.A, system.B.astype(complex)) + system.D


def _clean(X, slack, what: str, off_diagonal: bool = False) -> np.ndarray:
    """``X`` with the entries of size at most ``slack`` (their rounding error) set to 0; raises
    when a larger one is negative."""
    slack = np.broadcast_to(slack, X.shape)
    X = np.where(np.abs(X) <= slack, 0.0, X)
    bad = X < 0
    if off_diagonal:
        np.fill_diagonal(bad, False)
    if np.any(bad):
        if np.all(X[bad] >= -100 * slack[bad]):
            raise ValueError(f"{what} has a negative entry that may be rounding: {UNDECIDED}")
        raise ValueError(f"the system is not positive: {what} has a negative entry")
    return X


def _norms(X, axis) -> np.ndarray:
    """Norms of the rows (axis 1) or columns (axis 0), 1 for zero ones."""
    v = np.linalg.norm(X, axis=axis)
    return np.where(v > 0, v, 1.0)


def _equilibrate(M, A, B, C, scale):
    """Powers of two ``(rows, cols)`` such that the array with the blocks ``|M| * scale + |A|``,
    ``|B|`` and ``|C|``, with its rows and columns multiplied by them (and factors for the inputs
    and outputs), has entries of size about 1. The decisions of :func:`positive_form` then hardly
    depend on the units of the states, the equations, the inputs and the outputs."""
    n = len(A)
    S = np.block(
        [[np.abs(M) * scale + np.abs(A), np.abs(B)], [np.abs(C), np.zeros((len(C), B.shape[1]))]]
    )
    if min(S[:n, :n].max(axis=0).min(), S[:n, :n].max(axis=1).min()) == 0:
        raise ValueError("the pair (M, A) is not regular: a zero row or column")
    rows, cols = np.ones(S.shape[0]), np.ones(S.shape[1])
    for _ in range(20):
        X = S * rows[:, None] * cols
        r, c = X.max(axis=1), X.max(axis=0)
        rows /= np.sqrt(np.where(r > 0, r, 1.0))
        cols /= np.sqrt(np.where(c > 0, c, 1.0))
    return 2.0 ** np.round(np.log2(rows[:n])), 2.0 ** np.round(np.log2(cols[:n]))


@dataclass(frozen=True, eq=False)
class _Pencil:
    """The equations in balanced units with their finite and infinite part."""

    M: np.ndarray
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    cols: np.ndarray
    lam: float
    T: np.ndarray
    Ti: np.ndarray
    J: np.ndarray
    N: np.ndarray
    index: int
    noise: float
    rates: np.ndarray  # A_f in the basis T: lam I - J^{-1}

    @property
    def rate(self) -> float:
        """Size of the finite dynamics, 0 when it cannot be told from rounding."""
        size = float(np.linalg.norm(self.rates, 2))
        return size if size > self.noise * abs(self.lam) else 0.0


def _pencil(M, A, B, C, scale) -> _Pencil:
    rows, cols = _equilibrate(M, A, B, C, scale)
    M, A = M * rows[:, None] * cols, A * rows[:, None] * cols
    B, C = B * rows[:, None], C * cols
    lam, Eh, T, r, index, cond = _split(M, A, scale)
    if r == 0:
        raise ValueError("the system has no dynamics: every state follows the input directly")
    Ti = np.linalg.inv(T)
    noise = 64 * len(A) * np.finfo(float).eps * cond * np.linalg.cond(T)
    if noise > 1e-6:
        raise ValueError(UNDECIDED)
    J, N = Ti[:r] @ Eh @ T[:, :r], Ti[r:] @ Eh @ T[:, r:]
    # on the finite part A_f = E^D A^ = lam I - J^{-1} (from lam E^ - A^ = I)
    rates = lam * np.eye(r) - np.linalg.inv(J)
    return _Pencil(M, A, B, C, cols, lam, T, Ti, J, N, index, noise, rates)


def _pencil_at_its_rate(M, A, B, C) -> tuple[_Pencil, float]:
    """:func:`_pencil` with a scale that fits the finite dynamics. The first guess
    :math:`\\max |A| / \\max |M|` can be far too large, since the algebraic equations may have any
    units; the finite part would then drown in rounding. So the scale is lowered until it is at
    most 100 times the size of the finite dynamics, or until the equations can no longer be
    solved (then the finite part has no dynamics that can be told from rounding)."""
    size_A, size_M = np.max(np.abs(A)), np.max(np.abs(M))
    scale = float(size_A / size_M) if size_A > 0 and size_M > 0 else 1.0
    best, error = None, None
    for _ in range(12):
        try:
            found = _pencil(M, A, B, C, scale)
        except ValueError as exc:
            error = exc
            if best is not None:
                break
            scale *= 1e-3
            continue
        best = (found, scale)
        if found.rate >= 1e-2 * scale:
            break
        scale = found.rate if found.rate > 0 else scale * 1e-3
    if best is None:
        raise error
    return best


def _image_of_powers(E) -> tuple[np.ndarray, int]:
    """An orthonormal basis of the image of :math:`E^k` for large :math:`k`, and the first such
    :math:`k`. The basis is renewed after every multiplication, so that a fast state (small
    eigenvalue of ``E``) does not fade out with the powers; a size between the two limits
    raises, since it can be a very fast state or rounding."""
    n = len(E)
    size = np.linalg.norm(E, 2)
    U, index = np.eye(n), 0
    while U.shape[1]:
        X, sv, _ = np.linalg.svd(E @ U, full_matrices=False)
        keep = sv > RANK * size
        if np.any(~keep & (sv > n * ZERO * size)):
            raise ValueError(
                "finite and infinite part cannot be told apart in floating point: a state is "
                "too fast (rescale the system or replace that state by an algebraic one)"
            )
        if np.all(keep):
            break
        U, index = X[:, keep], index + 1
    return U, index


def _split(M, A, scale):
    """The finite and infinite parts of a regular pair: ``(shift, E, T, r, index, cond)`` where
    the first ``r`` columns of ``T`` span the finite and the others the infinite right deflating
    subspace, from the powers of :math:`\\hat E = (\\lambda M - A)^{-1} M`."""
    shifts = [f * scale for f in (1.0, 0.37, 2.3, 5.1, -0.71)]
    conds = [np.linalg.cond(lam * M - A) for lam in shifts]
    best = int(np.argmin(conds))
    if not conds[best] < 1e10:
        raise ValueError(
            "the pair (M, A) is not regular (no unique solution), or too close to that"
        )
    lam = shifts[best]
    Eh = np.linalg.solve(lam * M - A, M)
    U, index = _image_of_powers(Eh)
    Z, index_t = _image_of_powers(Eh.T)
    r = U.shape[1]
    if Z.shape[1] != r or index != index_t:
        raise ValueError(UNDECIDED)
    # the kernel of the powers is the orthogonal complement of the image for the transpose
    kernel = np.linalg.svd(Z.T)[2][r:].T if r else np.eye(len(M))
    return lam, Eh, np.hstack([U, kernel]), r, index, conds[best]


def positive_form(system) -> PositiveForm:
    """The finite and the polynomial part of a positive system, each with non-negative data.

    ``system`` is a :class:`ddma.core.LinearSystem` (returned as it is) or a
    :class:`ddma.core.LinearDescriptorSystem` :math:`M \\dot x = A x + B u` (or
    :math:`M x^+ = \\dots`), :math:`y = C x + D u`, with a square regular pair :math:`(M, A)`. The
    source writes :math:`E` for :math:`M`.

    With the projector :math:`P_r` on the finite part and :math:`A_f, B_f` of the source's eq.
    (4.13), a projector :math:`P_r \\ge 0` factors as :math:`V W^\\top` with :math:`V, W \\ge 0`,
    :math:`W^\\top V = I`, and :math:`(W^\\top A_f V, W^\\top B_f, C V)` is an ordinary positive
    system with the same finite dynamics (R-0168, item 3). Raises ``ValueError`` when the pair is
    not regular or a condition of the source's Theorem 2.3 fails: :math:`P_r \\ge 0`, the finite
    part positive, :math:`P_k \\ge 0`. (The source asks for the last one state by state; ddma only
    needs it for the outputs.)
    """
    if isinstance(system, LinearSystem):
        if not is_positive_system(system):
            raise ValueError("the system is not positive (see is_positive_system)")
        eye = np.eye(system.A.shape[0])
        return PositiveForm(system, system, (system.D,), 0, eye, eye, eye)
    if not isinstance(system, LinearDescriptorSystem):
        raise TypeError("give a LinearSystem or a LinearDescriptorSystem")
    if system.n_w or system.measurement_noise is not None:
        raise NotImplementedError("disturbances and measurement noise are not supported")
    om = system.output_map
    built = isinstance(om, (_LinearOutput, _FeedthroughOutput))
    if not (om is None or om is identity_output or built):
        raise NotImplementedError("the system has its own output map")
    M, A, B, C, D = system.M, system.A, system.B, system.C, system.D
    n = A.shape[1]
    if A.shape[0] != n:
        raise ValueError("as many equations as states are needed")
    if B.shape[1] == 0:
        raise ValueError("the system has no input")
    d = np.diag(M)
    if np.array_equal(M, np.diag(d)) and np.all(d > 0):  # an ordinary system, no decisions
        finite = _finite(system, A / d[:, None], B / d[:, None], C, D)
        if not is_positive_system(finite):
            raise ValueError("the system is not positive (see is_positive_system)")
        eye = np.eye(n)
        return PositiveForm(system, finite, (finite.D,), 0, eye, eye, eye)
    pencil, scale = _pencil_at_its_rate(M, A, B, C)
    M, A, B, C = pencil.M, pencil.A, pencil.B, pencil.C
    lam, T, Ti, J, N = pencil.lam, pencil.T, pencil.Ti, pencil.J, pencil.N
    cols, index, noise, r = pencil.cols, pencil.index, pencil.noise, len(J)
    Bh = np.linalg.solve(lam * M - A, B)
    Pr = T[:, :r] @ Ti[:r]
    Ji = np.linalg.inv(J)
    Af = T[:, :r] @ pencil.rates @ Ti[:r]
    Bf = T[:, :r] @ Ji @ Ti[:r] @ Bh
    size_J = np.linalg.norm(Ji, 2)
    # on the infinite part A^ = lam N - I
    Ai = np.linalg.inv(lam * N - np.eye(n - r)) if r < n else np.zeros((0, 0))
    # entries of the polynomial part are compared with the rounding error of their own products
    unit = noise * np.outer(_norms(C, 1), _norms(Bh, 0))
    poly = [np.array(D, float)]
    X = Ai @ (Ti[r:] @ Bh)
    size_N = np.linalg.norm(N @ Ai, 2) if r < n else 0.0
    for k in range(max(index, 1)):
        if k:
            X = N @ Ai @ X
            poly.append(np.zeros_like(poly[0]))
        Pk = poly[k] - C @ T[:, r:] @ X
        slack = unit * size_N**k * max(1.0, np.linalg.norm(Ai, 2) if r < n else 1.0)
        poly[k] = _clean(Pk, slack + (noise * np.abs(D) if k == 0 else 0.0),
                         f"coefficient {k} of the polynomial part")  # fmt: skip
    while len(poly) > 1 and not np.any(poly[-1]):
        poly.pop()
    poly = tuple(poly)
    Pr = _clean(Pr, noise * np.linalg.norm(Pr, 2), "the projector on the finite part")
    V, W, chosen = _factor_projector(Pr, r)
    v, w = _norms(V, 0), _norms(W, 0)
    ct = is_continuous_time(system.time)
    Ar = _clean(
        W.T @ Af @ V, noise * (abs(lam) + size_J) * np.outer(w, v), "the finite part's A", ct
    )
    Br = _clean(W.T @ Bf, noise * size_J * np.outer(w, _norms(Bh, 0)), "the finite part's B")
    Cr = _clean(C @ V, noise * np.outer(_norms(C, 1), v), "the finite part's C")
    # back to the units of the user; one state of the finite part per chosen original state
    t = cols[chosen]
    form = PositiveForm(
        source=system,
        finite=_finite(system, Ar * t[:, None] / t, Br * t[:, None], Cr / t, poly[0]),
        polynomial=poly,
        index=index,
        projector=Pr * cols[:, None] / cols,
        V=V * cols[:, None] / t,
        W=W / cols[:, None] * t,
    )
    _check_form(form, pencil, D, scale)
    return form


def _check_form(form: PositiveForm, pencil: _Pencil, D, scale: float) -> None:
    """Compares the transfer function of ``form`` with the equations at the scale of the
    computation, at the rates of the finite part and for constant inputs; raises when they
    differ by more than rounding."""
    M, A, B, C = pencil.M, pencil.A, pencil.B, pencil.C
    F = form.finite.A
    ct = is_continuous_time(form.finite.time)
    points = [(0.7 + 1.1j) * scale, 3.0 * scale, 0.0 if ct else 1.0]
    distance = np.abs(np.linalg.eigvals(F if ct else F - np.eye(len(F))))
    for d in {float(f"{x:.1e}") for x in distance if x > 0}:
        points += [1j * d] if ct else [np.exp(1j * min(d, 3.0))]
    for z in points:
        P = z * M - A
        if np.linalg.cond(P) > 1e12:  # a pole
            continue
        inner = np.linalg.solve(P, B.astype(complex))
        size = np.abs(C) @ np.abs(inner) + np.abs(D)
        floor = pencil.noise * np.outer(np.linalg.norm(C, axis=1), np.linalg.norm(inner, axis=0))
        if np.any(np.abs(form.transfer(z) - (C @ inner + D)) > 1e-6 * size + floor + 1e-300):
            raise ValueError(UNDECIDED)


def _finite(system, A, B, C, D) -> LinearSystem:
    return LinearSystem(
        A=A,
        B=B,
        C=C,
        D=D,
        state_space=_free(len(A)),
        input_space=system.input_space,
        time=system.time,
        name=(system.name + " " if system.name else "") + "(finite part)",
        input_names=system.input_names,
    )


def _factor_projector(Pr: np.ndarray, r: int):
    """:math:`P_r = V W^\\top` with non-negative factors, :math:`W^\\top V = I`. A projector
    :math:`P_r \\ge 0` has a canonical form with one positive block of rank 1 per finite dimension
    ([reis2009positivity], eq. (4.7), after Flor 1969); the column and the row of one index
    :math:`i` per block, divided by :math:`\\sqrt{(P_r)_{ii}}`, are the factors."""
    tol = 1e-7 * max(1.0, float(np.max(Pr)))
    left = [int(i) for i in np.argsort(-np.diag(Pr), kind="stable") if Pr[i, i] > tol]
    chosen: list[int] = []
    for i in left:
        if all(Pr[i, j] * Pr[j, i] <= tol**2 for j in chosen):
            chosen.append(i)
    chosen.sort()
    if len(chosen) != r:
        raise ValueError("the projector on the finite part has no non-negative factors")
    root = np.sqrt(np.diag(Pr)[chosen])
    V, W = Pr[:, chosen] / root, Pr[chosen].T / root
    scale = max(1.0, float(np.max(Pr)))
    if np.max(np.abs(V @ W.T - Pr)) > 1e-7 * scale or np.max(np.abs(W.T @ V - np.eye(r))) > 1e-7:
        raise ValueError("the projector on the finite part has no non-negative factors")
    return V, W, chosen


def _free(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


# ----------------------------------------------------------------------------- inequalities


def diagonal_gramian(A, B, *, continuous: bool, weights=None) -> np.ndarray:
    """The diagonal :math:`p \\ge 0` of a solution :math:`P = \\operatorname{diag}(p)` of

    .. math:: A P + P A^\\top + B B^\\top \\preceq 0 \\quad\\text{or}\\quad
              A P A^\\top - P + B B^\\top \\preceq 0

    (continuous or discrete time; [reis2009positivity], eqs. (3.1), (3.14)) for a stable positive
    :math:`A`, with a small :math:`\\sum_i` ``weights[i]`` :math:`p_i` (default: all 1, the
    trace). For the second inequality of the source pass :math:`A^\\top, C^\\top`.

    A semidefinite program (needs cvxpy) gives a candidate. Its remaining violation
    :math:`\\lambda > 0` is removed by adding a multiple of a strict solution in closed form:
    with :math:`K = -A` (:math:`I - A` in discrete time), :math:`K v = 1`, :math:`K^\\top w = 1`,
    :math:`X = \\operatorname{diag}(v_i / w_i)`, and :math:`F = A X + X A^\\top`
    (:math:`A X A^\\top - X`), the largest eigenvalue of the matrix
    :math:`\\sqrt{w_i} F_{ij} \\sqrt{w_j}` is at most -1 (R-0168, item 1).
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    n = len(A)
    v, w = _levels(A, continuous)
    weights = np.ones(n) if weights is None else np.asarray(weights, float)
    if weights.shape != (n,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("weights must be n non-negative numbers")
    if not np.any(B):
        return np.zeros(n)
    # p = x p' and the inequality multiplied by diag(sqrt(w)) from both sides: there the
    # closed-form solution is p' = 1 with largest eigenvalue <= -1, whatever the units are
    x, root = v / w, np.sqrt(w)
    if continuous:
        left = A * root[:, None] * x * root
    else:
        left = A * root[:, None] * np.sqrt(x)
    Br = B * root[:, None]
    BB = Br @ Br.T
    size = float(np.linalg.norm(BB, 2))

    def lhs(p):
        S = left * p + (left * p).T if continuous else (left * p) @ left.T - np.diag(v * p)
        return (S + S.T) / 2 + BB

    p = _solve_inequality(left, v, BB / size, continuous, weights * x)
    p = np.zeros(n) if p is None else np.clip(p, 0.0, None) * size
    for _ in range(3):
        S = lhs(p)
        terms = float(np.max(np.abs(left) @ p, initial=0.0) + np.max(v * p))
        rounding = 8 * n * np.finfo(float).eps * (np.linalg.norm(S, 2) + size + terms)
        excess = float(np.linalg.eigvalsh(S)[-1]) + rounding
        if excess <= 0:
            return p * x
        p = p + 1.01 * excess
    if float(np.linalg.eigvalsh(lhs(p))[-1]) > 0:
        raise ValueError(
            "no diagonal solution found in floating point (the system is nearly unstable, or its "
            "states have very different rates)"
        )
    return p * x


def _solve_inequality(left, v, BB, continuous, weights):
    """The candidate of :func:`diagonal_gramian`, or None when the solver fails (the closed-form
    solution is then used alone)."""
    try:
        import cvxpy as cp
    except ImportError as exc:  # pragma: no cover - CI installs cvxpy
        raise ImportError(
            "positive_balanced_truncation needs cvxpy (pip install 'ddma[sdp]')"
        ) from exc
    n = len(left)
    p = cp.Variable(n, nonneg=True)
    P = cp.diag(p)
    if continuous:
        S = left @ P + P @ left.T + BB
    else:
        S = left @ P @ left.T - cp.diag(cp.multiply(v, p)) + BB
    top = float(np.max(weights)) or 1.0
    problem = cp.Problem(cp.Minimize((weights / top) @ p), [(S + S.T) / 2 << 0])
    try:
        with warnings.catch_warnings():  # an inaccurate candidate is repaired by the caller
            warnings.simplefilter("ignore")
            problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return None
    if p.value is None or not np.all(np.isfinite(p.value)):
        return None
    return np.asarray(p.value, float)


# ----------------------------------------------------------------------------- reduction


@dataclass(frozen=True, eq=False)
class PositiveReduction:
    """The result of :func:`positive_balanced_truncation`.

    - ``form``: the full system split by :func:`positive_form`; ``form.finite`` is what is reduced;
    - ``reduced_finite``: the reduced ordinary positive system;
    - ``reduced``: the reduced model. The same as ``reduced_finite`` when the polynomial part is a
      constant, else a :class:`ddma.core.LinearDescriptorSystem` that adds the polynomial part;
    - ``order``, ``kept``, ``removed``: number and indices (from 0) of the states of
      ``form.finite`` that stay and go;
    - ``variant``: ``"truncation"`` or ``"singular_perturbation"``;
    - ``p``, ``q``: diagonals of the solutions of the two inequalities;
    - ``gap``: :math:`\\Delta \\ge 0`, the gap of the gains for constant inputs between the full
      and the *truncated* model, one row per output and one column per input.
    """

    form: PositiveForm
    reduced_finite: LinearSystem
    reduced: Any
    kept: tuple
    removed: tuple
    variant: str
    p: np.ndarray
    q: np.ndarray
    gap: np.ndarray = field(repr=False)

    @property
    def order(self) -> int:
        """Number of states kept."""
        return len(self.kept)

    @property
    def continuous(self) -> bool:
        """True in continuous time."""
        return is_continuous_time(self.form.finite.time)

    @property
    def sigma(self) -> np.ndarray:
        """:math:`\\sigma_i = \\sqrt{p_i q_i}` for every state of ``form.finite``, in its order."""
        return np.sqrt(self.p * self.q)

    @property
    def lyapunov_bound(self) -> float:
        """:math:`2 \\sum_{\\text{removed}} \\sigma_i \\ge \\|G - G_r\\|_\\infty`
        ([reis2009positivity], eqs. (3.10), (3.18); any removed set: R-0168, item 1)."""
        return 2.0 * float(np.sum(self.sigma[list(self.removed)]))

    @property
    def gain_bound(self) -> float:
        """A second bound on :math:`\\|G - G_r\\|_\\infty` (R-0168, item 2): :math:`\\|\\Delta\\|_2`
        for truncation, where it is the exact value, and :math:`2 \\|\\Delta\\|_2` for the
        singular perturbation variant."""
        d = float(np.linalg.norm(self.gap, 2))
        return d if self.variant == "truncation" else 2.0 * d

    @property
    def energy_bound(self) -> float:
        """The smaller of :attr:`lyapunov_bound` and :attr:`gain_bound`: from zero first states
        the energy of the output error, :math:`(\\int |y - y_r|^2)^{1/2}`, is at most this number
        times that of the input."""
        return min(self.lyapunov_bound, self.gain_bound)

    def _inputs(self, U) -> Box:
        inp = self.form.finite.input_space
        m = self.form.finite.B.shape[1]
        return _box(U, m, "U", default=inp if isinstance(inp, Box) else None)

    def error_interval(self, U=None) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` with :math:`lo_i \\le y_i(t) - y_{r,i}(t) \\le hi_i` at every time, from
        zero first states and for every input with values in the box ``U`` (default: the system's
        input space) shared by both systems (R-0168, item 2).

        For truncation both ends are approached by constant inputs when :math:`0 \\in U`, and
        with :math:`U \\ge 0` the reduced output is never above the true one."""
        U = self._inputs(U)
        hi = self.gap @ np.maximum(U.hi, 0.0)
        lo = self.gap @ np.minimum(U.lo, 0.0)
        if self.variant == "truncation":
            return lo, hi
        return lo - hi, hi - lo

    def peak_error_bound(self, U=None) -> PeakErrorBound:
        """:meth:`error_interval` as a :class:`ddma.methods.reduction.PeakErrorBound`: one number
        per output, for every time, from zero first states."""
        U = self._inputs(U)
        lo, hi = self.error_interval(U)
        n = self.form.finite.A.shape[0]
        eps = np.maximum(-lo, hi)
        return PeakErrorBound(
            epsilon=eps,
            initial_part=np.zeros_like(eps),
            input_part=eps,
            method="gain_gap",
            X0=Box(np.zeros(n), np.zeros(n)),
            U=U,
            sources=(Citation(SOURCE, "eqs. (3.8), (3.9), (3.17): the reduced models"),),
            results=("R-0168",),
            note="gap of the gains for constant inputs of a positive error system (R-0168, item 2)",
            truncation=self,
        )

    def _check_record(self, U: Box) -> None:
        """Refuse first states other than 0 and limits on the states: R-0030 needs every input
        enabled in every state."""
        source = self.form.source
        X, X0 = source.state_space, source.initial
        n = source.A.shape[1]
        if X0 is not None and X0 is not X:
            zero = isinstance(X0, Box) and not np.any(X0.lo) and not np.any(X0.hi)
            if not zero:
                raise ValueError(
                    "the bounds hold from zero first states, and the system declares others"
                )
        if X is None:
            return
        above = isinstance(X, Box) and np.all(np.isposinf(X.hi))
        free = above and np.all(np.isneginf(X.lo))
        # an ordinary positive system with inputs >= 0 never leaves the non-negative states
        orthant = above and isinstance(source, LinearSystem) and np.all(np.isin(X.lo, [0, -np.inf]))
        if not (free or (orthant and np.all(U.lo >= 0))):
            raise ValueError(
                f"the state space must be all of R^{n} (or, for an ordinary system with inputs "
                ">= 0, all non-negative states): the relation needs every input enabled in every "
                "state"
            )

    def as_abstraction(self, U=None) -> Abstraction:
        """The :class:`ddma.core.Abstraction` from the full system (``form.finite``) to the
        reduced one: an approximate bisimulation with the same input on both sides and the
        precision of :meth:`peak_error_bound`, on the pairs reachable from zero first states
        (R-0030, Thm. 1 and Cor. 2, used as in :mod:`ddma.methods.reduction`).

        Refused when the polynomial part has degree 1 or more (the output then depends on
        derivatives of the input or on future inputs, which a transition system does not have),
        when the system declares first states other than 0, and when it limits its states."""
        if self.form.degree > 0:
            raise ValueError(
                "the output depends on derivatives of the input or on future inputs "
                "(polynomial part of degree >= 1): no relation between transition systems"
            )
        bound = self.peak_error_bound(U)
        self._check_record(bound.U)
        k = self.order
        zero = Box(np.zeros(k), np.zeros(k))
        outputs = _free(len(bound.epsilon))
        concrete = replace(
            self.form.finite, input_space=bound.U, initial=bound.X0, output_space=outputs
        )
        reduced = replace(
            self.reduced_finite, input_space=bound.U, initial=zero, output_space=outputs
        )
        relation = Relation(
            "simulation",
            left="concrete",
            output_match=Distance(),
            precision=Precision(np.asarray(bound.epsilon, float)),
            witness=None,
            interface=SameInput(),
            two_sided=True,
        )
        assumptions = [
            Assumption(
                "positive_and_stable",
                "the full system is positive and asymptotically stable (checked; stability "
                "numerically)",
            ),
            Assumption("zero_first_states", "both systems start at 0"),
            Assumption(
                "shared_inputs",
                "both systems receive the same input, with values in U"
                + (" (measurable signals)" if self.continuous else ""),
                parameters={"U_lo": bound.U.lo, "U_hi": bound.U.hi},
            ),
            Assumption(
                "floating_point",
                "linear equations and sums computed in floating point; rounding is not bounded",
                certified=False,
            ),
        ]
        if isinstance(self.form.source, LinearDescriptorSystem):
            assumptions.append(
                Assumption(
                    "finite_part",
                    "the concrete system of this record is the ordinary system with the same "
                    "outputs as the implicit equations from a zero finite part (computed in "
                    "floating point)",
                    certified=False,
                    results=("R-0168",),
                )
            )
        if self.continuous:
            assumptions.append(
                Assumption(
                    "continuous_time",
                    "the bound holds at every time; as a relation between transition systems it "
                    "is read on the systems sampled at any period, inputs being curves on one "
                    "sampling interval (R-0030, which is stated in discrete time)",
                    results=("R-0030",),
                )
            )
        assumptions = tuple(assumptions)
        relation_holds = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            sources=bound.sources,
            results=("R-0030", "R-0168"),
            note="peak output error bound with shared inputs => approximate bisimulation on the "
            "jointly reachable pairs (R-0030 Thm. 1, Cor. 2; new, reviewed). " + bound.note,
        )
        peak = Guarantee(
            ErrorBound(metric="|y_i - y_r,i| for all times, per output", value=bound.epsilon),
            assumptions=assumptions,
            sources=bound.sources,
            results=("R-0168",),
            note=bound.note,
        )
        energy = Guarantee(
            ErrorBound(
                metric="energy of y - y_r (square root) per energy of u (square root)",
                value=self.energy_bound,
            ),
            assumptions=assumptions,
            sources=(Citation(SOURCE, "Thms. 3.2 and 3.3"),),
            results=("R-0168",),
            note=f"2 sum sigma_i = {self.lyapunov_bound:.6g}, from the gains "
            f"{self.gain_bound:.6g}; the smaller one",
        )
        method = Method(
            "ddma.positive_reduction.positive_balanced_truncation",
            sources=(Citation(SOURCE, "Secs. 3 and 4"),),
            parameters={
                "order": self.order,
                "variant": self.variant,
                "time": "continuous" if self.continuous else "discrete",
            },
        )
        return Abstraction(concrete, reduced, relation, (relation_holds, peak, energy), method)


def positive_balanced_truncation(
    system, order: int | None = None, *, keep=None, variant: str = "truncation"
) -> PositiveReduction:
    """Reduce a stable positive system to a smaller stable positive one ([reis2009positivity]).

    ``system`` is a :class:`ddma.core.LinearSystem` or a :class:`ddma.core.LinearDescriptorSystem`
    (split by :func:`positive_form` first; only the finite part is reduced). ``order`` is the number
    of states to keep, those with the largest :math:`\\sigma_i = \\sqrt{p_i q_i}`; ``keep`` names
    them instead (indices from 0 into the states of the finite part).
    ``variant``: ``"truncation"`` (eq. (3.8)) or ``"singular_perturbation"`` (eqs. (3.9), (3.17)).

    The diagonal solutions follow the source's advice at the end of Sec. 3: the trace is
    minimised first, which ranks the states, then the part of the trace that belongs to the
    removed states (:func:`diagonal_gramian`), and the smaller of the two bounds is kept. The
    bounds of :class:`PositiveReduction` do not depend on how good these solutions are.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if (order is None) == (keep is None):
        raise ValueError("give either order or keep")
    form = positive_form(system)
    s = form.finite
    A, B, C, D = s.A, s.B, s.C, s.D
    n = A.shape[0]
    ct = is_continuous_time(s.time)
    _levels(A, ct)  # stable

    def both(weights=None):
        return (
            diagonal_gramian(A, B, continuous=ct, weights=weights),
            diagonal_gramian(A.T, C.T, continuous=ct, weights=weights),
        )

    if keep is not None:
        kept = sorted({int(i) for i in keep})
        if len(kept) != len(list(keep)) or not kept or kept[0] < 0 or kept[-1] >= n:
            raise ValueError(f"keep must hold different indices from 0 to {n - 1}")
        if len(kept) == n:
            raise ValueError("keep names every state: nothing to remove")
    elif not 1 <= int(order) < n:
        raise ValueError(f"order must lie in 1..{n - 1} (the finite part has {n} states)")
    p, q = both()
    if keep is None:
        kept = sorted(int(i) for i in np.argsort(-(p * q), kind="stable")[: int(order)])
    removed = [i for i in range(n) if i not in kept]
    weights = np.zeros(n)
    weights[removed] = 1.0
    p2, q2 = both(weights)
    if np.sum(np.sqrt(p2 * q2)[removed]) < np.sum(np.sqrt(p * q)[removed]):
        p, q = p2, q2

    A11, A12 = A[np.ix_(kept, kept)], A[np.ix_(kept, removed)]
    A21, A22 = A[np.ix_(removed, kept)], A[np.ix_(removed, removed)]
    K22 = _loss(A22, ct)  # nonsingular M-matrix, inverse >= 0
    X = np.maximum(np.linalg.solve(K22, np.hstack([A21, B[removed]])), 0.0)
    Xa, Xb = X[:, : len(kept)], X[:, len(kept) :]
    Asp, Bsp = A11 + A12 @ Xa, B[kept] + A12 @ Xb
    Csp, Dsp = C[:, kept] + C[:, removed] @ Xa, D + C[:, removed] @ Xb
    # Delta = G_sp(0) - G_t(0) as a sum of non-negative terms (no cancellation): with
    # x_t = K_t^{-1} B_1, x_s = K_sp^{-1} B_sp and x_s - x_t = K_sp^{-1} (A12 Xa x_t + A12 Xb)
    xt = np.maximum(np.linalg.solve(_loss(A11, ct), B[kept]), 0.0)
    dx = np.maximum(np.linalg.solve(_loss(Asp, ct), A12 @ (Xa @ xt + Xb)), 0.0)
    gap = C[:, kept] @ dx + C[:, removed] @ (Xa @ (xt + dx) + Xb)
    if variant == "truncation":
        Ar, Br, Cr, Dr = A11, B[kept], C[:, kept], D
    else:
        Ar, Br, Cr, Dr = Asp, Bsp, Csp, Dsp
    _levels(Ar, ct)  # stable, as the theory says
    reduced_finite = LinearSystem(
        A=Ar,
        B=Br,
        C=Cr,
        D=Dr,
        state_space=_free(len(kept)),
        input_space=s.input_space,
        time=s.time,
        name=(s.name + " " if s.name else "") + f"(positive reduction, k={len(kept)})",
        input_names=s.input_names,
    )
    return PositiveReduction(
        form=form,
        reduced_finite=reduced_finite,
        reduced=_with_polynomial(reduced_finite, form.polynomial),
        kept=tuple(kept),
        removed=tuple(removed),
        variant=variant,
        p=p,
        q=q,
        gap=gap,
    )


def _with_polynomial(finite: LinearSystem, polynomial: tuple):
    """``finite`` plus the terms :math:`P_k s^k`, :math:`k \\ge 1`: extra states
    :math:`z_0 = u`, :math:`z_k = \\dot z_{k-1}` (or :math:`z_{k-1}^+`) and the output
    :math:`y = C x + D u + \\sum_{k \\ge 1} P_k z_k`."""
    d = len(polynomial) - 1
    if d == 0:
        return finite
    n, m = finite.B.shape
    N = n + (d + 1) * m
    M, A = np.zeros((N, N)), np.zeros((N, N))
    B = np.zeros((N, m))
    M[:n, :n], A[:n, :n], B[:n] = np.eye(n), finite.A, finite.B
    A[n:, n:] = np.eye((d + 1) * m)  # 0 = z_0 - u, z_{k-1}' = z_k
    B[n : n + m] = -np.eye(m)
    for k in range(1, d + 1):
        M[n + k * m : n + (k + 1) * m, n + (k - 1) * m : n + k * m] = np.eye(m)
    C = np.hstack([finite.C, np.zeros_like(finite.D), *polynomial[1:]])
    return LinearDescriptorSystem(
        M=M,
        A=A,
        B=B,
        C=C,
        D=finite.D,
        state_space=_free(N),
        input_space=finite.input_space,
        time=finite.time,
        name=finite.name,
        input_names=finite.input_names,
    )
