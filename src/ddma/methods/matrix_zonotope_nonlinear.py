"""Data-driven reachability of polynomial systems with matrix zonotopes (Alanwar, Koch,
Allgöwer and Johansson, IEEE TAC 68(5), 2023; roadmap M3.3), Sec. V-A: Algorithm 5 and the
polynomial variants of Algorithms 2 and 3 (Remark 8).

The system is an unknown discrete-time polynomial system with process noise in a known
zonotope,

.. math:: x(k+1) = f_p(x(k), u(k)) + w(k), \\qquad f_p(z) = \\Theta_{tr} h(z), \\quad
    w(k) \\in \\mathcal{Z}_w,

([alanwar2023datadriven], eqs. (47)-(49)), where :math:`z = (x, u)`, the vector :math:`h(z)`
lists monomials that include all those of :math:`f_p` (known, for example, from an upper bound
on its degree), and the coefficients :math:`\\Theta_{tr}` are unknown. The linear method of
:mod:`ddma.methods.matrix_zonotope_reachability` carries over with the data matrix
:math:`\\Omega = [h(x(0), u(0)) \\dots h(x(T-1), u(T-1))]` in place of :math:`[X_-; U_-]`:

- :class:`MonomialBasis`: the monomials :math:`h`, their values and their ranges on boxes;
- :func:`consistent_coefficients` (Lemma 2, eq. (50)): the matrix zonotope
  :math:`\\mathcal{M}^p_\\Sigma = (X_+ - \\mathcal{M}_w) \\Omega^\\dagger`;
- :func:`consistent_coefficients_constrained` (Remark 8 with Alg. 2): the constrained matrix
  zonotope with the noise cut by the kernel of :math:`\\Omega`;
- :func:`ddma.methods.matrix_zonotope_reachability.with_side_information` applies unchanged to
  either set (Remark 8: :math:`|\\bar Q \\Theta_{tr} - \\bar Y| \\le \\bar R`);
- :func:`polynomial_reachable_sets` (Alg. 5, lines 4-6): :math:`\\hat{\\mathcal{R}}^p_{k+1} =
  \\mathcal{M}^p_\\Sigma\\, h(\\mathrm{int}(\\hat{\\mathcal{R}}^p_k), \\mathrm{int}(\\mathcal{U}_k))
  + \\mathcal{Z}_w` with interval hulls and interval arithmetic for the monomials;
- :class:`PolynomialOracle`: the one-step map as a successor oracle
  (:mod:`ddma.core.bound.oracles`), the form in which the comparison harness turns it into a grid
  abstraction, optionally sharpened by the mean value form of interval analysis
  (not in the source).

Guarantee (Lemma 2, Thm. 4; theory register R-0092): when :math:`\\Omega` has full row rank,
:math:`\\Theta_{tr}` lies in each set of coefficients, and every computed set contains the
exact reachable set for all inputs in :math:`\\mathcal{U}_k` and noise in
:math:`\\mathcal{Z}_w`, provided that :math:`h` holds every monomial of :math:`f_p`. A
worst-case statement, no probability.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools

import numpy as np

from ..core import (
    Assumption,
    Citation,
    ConstrainedMatrixZonotope,
    Guarantee,
    MatrixZonotope,
    Zonotope,
)
from .matrix_zonotope_reachability import (
    SOURCE,
    DataDrivenReach,
    _as_set,
    _describe,
    _input_set,
    _is_empty,
    _reduce,
    constrained_models_from_regressor,
    data_columns,
    models_from_regressor,
    noise_zonotope,
    reach_guarantee,
)

__all__ = [
    "MonomialBasis",
    "PolynomialOracle",
    "consistent_coefficients",
    "consistent_coefficients_constrained",
    "contains_coefficients",
    "polynomial_guarantee",
    "polynomial_reach_step",
    "polynomial_reachable_sets",
]


# ----------------------------------------------------------------------------- monomials


def _power_range(lo, hi, a):
    """The exact range ``(plo, phi)`` of :math:`t^a` for t in ``[lo, hi]`` (arrays) and an
    integer ``a >= 1`` [elementary: increasing for odd a; for even a the minimum is 0 when
    the interval contains 0]."""
    p, q = lo**a, hi**a
    if a % 2:
        return p, q
    low = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(p, q))
    return low, np.maximum(p, q)


def _product_range(alo, ahi, blo, bhi):
    """The range of a product of two independent factors in intervals (interval arithmetic)."""
    c = np.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi])
    return c.min(axis=0), c.max(axis=0)


class MonomialBasis:
    """The vector of monomials :math:`h(z) = (z_1^{\\alpha_{j,1}} \\cdots
    z_{n_z}^{\\alpha_{j,n_z}})_{j=1..m_a}` in :math:`z = (x, u)` ([alanwar2023datadriven],
    eqs. (48)-(49)).

    ``exponents``: the ``(m_a, n_z)`` array of the :math:`\\alpha_j` (non-negative integers,
    distinct rows: a repeated monomial would make :math:`\\Omega` rank deficient); ``n_x``:
    how many of the variables are states (the rest are inputs)."""

    def __init__(self, exponents, n_x: int):
        E = np.atleast_2d(np.asarray(exponents))
        if E.size == 0:
            raise ValueError("give at least one monomial")
        if not np.array_equal(E, np.round(E)) or np.any(E < 0):
            raise ValueError("exponents must be non-negative integers")
        E = E.astype(int)
        if len(np.unique(E, axis=0)) < len(E):
            raise ValueError("a monomial is listed twice (Omega would not have full row rank)")
        if not 1 <= int(n_x) <= E.shape[1]:
            raise ValueError(f"n_x must be between 1 and {E.shape[1]} variables, got {n_x}")
        self.exponents = E
        self.n_x = int(n_x)

    @classmethod
    def up_to_degree(cls, n_x: int, n_u: int, degree: int) -> MonomialBasis:
        """All monomials in :math:`(x, u)` of total degree at most ``degree``, the constant
        first ([alanwar2023datadriven], Sec. V-A: enough when an upper bound on the degree of
        :math:`f_p` is known); there are :math:`\\binom{n_x + n_u + d}{d}`."""
        nz = int(n_x) + int(n_u)
        if int(degree) < 0:
            raise ValueError("degree must be >= 0")
        rows = []
        for d in range(int(degree) + 1):
            for combo in itertools.combinations_with_replacement(range(nz), d):
                rows.append(np.bincount(np.array(combo, int), minlength=nz))
        return cls(np.array(rows), n_x)

    @property
    def n_z(self) -> int:
        """Number of variables :math:`n_x + n_u`."""
        return self.exponents.shape[1]

    @property
    def n_u(self) -> int:
        """Number of inputs."""
        return self.n_z - self.n_x

    def __len__(self) -> int:
        return len(self.exponents)

    @property
    def degree(self) -> int:
        """The largest total degree."""
        return int(self.exponents.sum(axis=1).max())

    def names(self) -> list[str]:
        """Readable names, e.g. ``["1", "x1", "u1", "x1^2", "x1 u1"]``."""
        var = [f"x{i + 1}" for i in range(self.n_x)] + [f"u{i + 1}" for i in range(self.n_u)]
        out = []
        for row in self.exponents:
            parts = [v if a == 1 else f"{v}^{a}" for v, a in zip(var, row) if a]
            out.append(" ".join(parts) or "1")
        return out

    def _rows(self, z):
        z = np.atleast_2d(np.asarray(z, float))
        if z.shape[1] != self.n_z:
            raise ValueError(f"points must have {self.n_z} coordinates (x, u), got {z.shape[1]}")
        return z

    def evaluate(self, z) -> np.ndarray:
        """:math:`h(z)` for the rows of ``z`` (k, n_z): shape (k, m_a)."""
        z = self._rows(z)
        return np.prod(z[:, None, :] ** self.exponents[None, :, :], axis=2)

    def interval(self, lo, hi):
        """``(hlo, hhi)``, shape (k, m_a): the range of every monomial on the boxes
        ``[lo, hi]`` (rows, (k, n_z)), as in Alg. 5, line 5. Each range is exact, since
        every variable appears in one power of the monomial [elementary]; the box of all of
        them forgets that the monomials share their variables."""
        lo, hi = self._rows(lo), self._rows(hi)
        if np.any(lo > hi):
            raise ValueError("lo must be <= hi")
        hlo = np.ones((len(lo), len(self)))
        hhi = np.ones((len(lo), len(self)))
        for i in range(self.n_z):
            for a in np.unique(self.exponents[:, i]):
                if a == 0:
                    continue
                j = np.flatnonzero(self.exponents[:, i] == a)
                p, q = _power_range(lo[:, i], hi[:, i], int(a))
                hlo[:, j], hhi[:, j] = _product_range(hlo[:, j], hhi[:, j], p[:, None], q[:, None])
        return hlo, hhi

    def derivative_interval(self, lo, hi):
        """``(dlo, dhi)``, shape (k, m_a, n_z): the ranges of :math:`\\partial h_j /
        \\partial z_i` on the boxes ``[lo, hi]`` (each is a multiple of a monomial, so its
        range is exact)."""
        lo, hi = self._rows(lo), self._rows(hi)
        dlo = np.zeros((len(lo), len(self), self.n_z))
        dhi = np.zeros_like(dlo)
        for i in range(self.n_z):
            j = np.flatnonzero(self.exponents[:, i] > 0)
            if j.size == 0:
                continue
            E = self.exponents[j].copy()
            a = E[:, i].copy()
            E[:, i] -= 1  # rows stay distinct: the same shift for all of them
            p, q = MonomialBasis(E, self.n_x).interval(lo, hi)
            dlo[:, j, i], dhi[:, j, i] = a * p, a * q
        return dlo, dhi

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, MonomialBasis)
            and self.n_x == other.n_x
            and np.array_equal(self.exponents, other.exponents)
        )

    __hash__ = None

    def __repr__(self) -> str:
        return f"MonomialBasis({', '.join(self.names())})"


# ----------------------------------------------------------------------------- coefficients


def _omega(data, basis, inputs, successors):
    Xm, Um, Xp = data_columns(data, inputs, successors)
    if (Xm.shape[0], Um.shape[0]) != (basis.n_x, basis.n_u):
        raise ValueError(
            f"the data have {Xm.shape[0]} states and {Um.shape[0]} inputs, the monomials "
            f"{basis.n_x} and {basis.n_u}"
        )
    Om = basis.evaluate(np.vstack([Xm, Um]).T).T
    return Om, Xp


_OMEGA = {"name": "Omega = h(X_-, U_-)", "rows": "number of monomials"}


def _notes(algorithm, Zw, basis) -> dict:
    return {
        "algorithm": algorithm,
        "data_noise": _describe(Zw),
        "monomials": {"exponents": basis.exponents.tolist(), "n_x": basis.n_x},
    }


def consistent_coefficients(data, W, basis, inputs=None, successors=None) -> MatrixZonotope:
    """The matrix zonotope :math:`\\mathcal{M}^p_\\Sigma = (X_+ - \\mathcal{M}_w)
    \\Omega^\\dagger` of ``(n_x, m_a)`` matrices that contains every :math:`\\Theta`
    consistent with the data and the noise bound ([alanwar2023datadriven], Lemma 2,
    eq. (50); Alg. 5, lines 2-3).

    ``basis``: the :class:`MonomialBasis` :math:`h`; the other arguments as in
    :func:`~ddma.methods.matrix_zonotope_reachability.consistent_models`. Raises
    ``ValueError`` when :math:`\\Omega` lacks full row rank (Lemma 2's condition,
    Remark 7)."""
    Om, Xp = _omega(data, basis, inputs, successors)
    Zw = noise_zonotope(W, Xp.shape[0])
    Mw = MatrixZonotope.from_zonotope_columns(Zw, Xp.shape[1])
    out = models_from_regressor(Om, Xp, Mw, **_OMEGA)
    out.annotations = _notes("1", Zw, basis)
    return out


def consistent_coefficients_constrained(
    data, W, basis, inputs=None, successors=None, *, compress: bool = True
) -> ConstrainedMatrixZonotope:
    """The polynomial variant of Alg. 2 ([alanwar2023datadriven], Remark 8): the set of
    :func:`consistent_coefficients` with the noise matrices restricted to those with
    :math:`(X_+ - W_-) K = 0`, :math:`K` a basis of the kernel of :math:`\\Omega`, since only
    those are explained by some :math:`\\Theta`. Arguments and errors as in
    :func:`~ddma.methods.matrix_zonotope_reachability.consistent_models_constrained`: data
    that no :math:`\\Theta` with noise in :math:`\\mathcal{Z}_w` explains are refused, which
    can reveal a basis that misses a monomial."""
    Om, Xp = _omega(data, basis, inputs, successors)
    Zw = noise_zonotope(W, Xp.shape[0])
    Mw = MatrixZonotope.from_zonotope_columns(Zw, Xp.shape[1])
    out = constrained_models_from_regressor(Om, Xp, Mw, compress=compress, **_OMEGA)
    out.annotations = _notes("2", Zw, basis)
    return out


def contains_coefficients(models, Theta, tol: float = 1e-6) -> bool:
    """Whether the ``(n_x, m_a)`` matrix ``Theta`` lies in the set ``models``, with every entry
    measured in units of the spread of the set's generators in that entry.

    The same question as :meth:`ddma.core.ConstrainedMatrixZonotope.contains`, on the image of
    the set under an invertible diagonal map of the entries [elementary]. The scaling matters
    here: the coefficients of high-degree monomials can be known to 1e-7, which is the size of
    the linear program's own tolerance, and then the unscaled test can reject a member.
    Entries without spread are compared directly, to ``tol`` relative to their size."""
    Z = models.as_constrained_zonotope()
    v = np.asarray(Theta, float).reshape(-1, order="F")
    if v.size != Z.dim:
        raise ValueError(f"Theta must have shape {models.shape}")
    size = np.abs(Z.generators).max(axis=1, initial=0.0)
    fixed = size <= 1e-14 * np.maximum(1.0, np.abs(Z.center))
    if np.any(np.abs(v - Z.center)[fixed] > tol * np.maximum(1.0, np.abs(Z.center[fixed]))):
        return False
    if np.all(fixed):
        return not Z.is_empty()
    D = np.diag(1.0 / size[~fixed]) @ np.eye(v.size)[~fixed]
    # centred first, so that the scaled numbers stay moderate
    S = Z.translate(-Z.center).linear_map(D)
    return bool(S.contains(D @ (v - Z.center), tol))


# ----------------------------------------------------------------------------- reachability


def _check_basis(models, basis):
    if models.shape[1] != len(basis):
        raise ValueError(f"the models have {models.shape[1]} columns, the basis {len(basis)}")
    noted = models.annotations.get("monomials")
    if noted is not None and noted["exponents"] != basis.exponents.tolist():
        raise ValueError("the models were built with other monomials than the given basis")


def polynomial_reach_step(
    models, basis, R, U, W, *, order=None, method: str = "girard", max_constraints=None
):
    """One step :math:`\\mathcal{M}^p h(\\mathrm{int}(\\mathcal{R}), \\mathrm{int}(\\mathcal{U}))
    + \\mathcal{Z}_w` ([alanwar2023datadriven], Alg. 5, line 5; Remark 8 for constrained
    ``models``), reduced to ``order`` when given. The interval of monomials is a box, taken
    as a zonotope in the product of Prop. 2."""
    _check_basis(models, basis)
    Zw = noise_zonotope(W, models.shape[0])
    Rb, Ub = _as_set(R).box_hull(), _input_set(U, 0).box_hull()
    hlo, hhi = basis.interval(np.hstack([Rb.lo, Ub.lo]), np.hstack([Rb.hi, Ub.hi]))
    c, r = (hlo[0] + hhi[0]) / 2, (hhi[0] - hlo[0]) / 2
    H = Zonotope(c, np.diag(r)[:, r > 0])
    if models.n_constraints > 0:
        H = H.to_constrained()
    nxt = models.times(H).minkowski_sum(Zw)
    if _is_empty(nxt):
        raise ValueError("the next set is empty: the set of coefficients or a given set is empty")
    out = _reduce(nxt, order, method, max_constraints)
    return nxt if _is_empty(out) else out


def polynomial_guarantee(models, steps: int, W, basis, algorithm: str) -> Guarantee:
    """The guarantee of :func:`polynomial_reachable_sets`: as
    :func:`~ddma.methods.matrix_zonotope_reachability.reach_guarantee`, with the assumption
    that the system is a polynomial in the monomials of ``basis`` in place of linearity
    ([alanwar2023datadriven], Lemma 2, Thm. 4, Remark 8; R-0092)."""
    g = reach_guarantee(models, steps, W, algorithm)
    system = Assumption(
        name="polynomial_system",
        statement="x(k+1) = Theta_tr h(x(k), u(k)) + w(k) with unknown Theta_tr and h the given "
        "monomials, for the data and for the analysis (eqs. (47), (49))",
        certified=False,
        parameters={"monomials": basis.names()},
        source=Citation(SOURCE, "eqs. (47)-(49)"),
    )
    side = tuple(
        dataclasses.replace(
            a,
            statement="|Q Theta_tr - Y| <= R elementwise (Remark 8)",
            source=Citation(SOURCE, "Remark 8, eq. (32)"),
        )
        if a.name == "side_information"
        else a
        for a in g.assumptions
        if a.name != "linear_system"
    )
    what = {
        "1": "Algorithm 5",
        "2": "the polynomial variant of Algorithm 2",
        "3": "the polynomial variant of Algorithm 3",
    }[algorithm]
    theorem = "Lemma 2, Thm. 4" if algorithm == "1" else "Lemma 2, Thm. 4, Remark 8"
    known = models.annotations.get("data_noise") is not None
    return dataclasses.replace(
        g,
        assumptions=(system, *side),
        sources=(Citation(SOURCE, theorem), Citation(SOURCE, "Prop. 2 (product enclosure)")),
        results=("R-0092",),
        note=f"{what} of {SOURCE}; "
        + ("Omega has full row rank (checked); " if known else "")
        + "floating point, not outward-rounded",
    )


def polynomial_reachable_sets(
    models,
    basis,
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
    """:math:`\\mathcal{R}_0 = \\mathcal{X}_0`, :math:`\\mathcal{R}_{k+1} = \\mathcal{M}^p
    h(\\mathrm{int}(\\mathcal{R}_k), \\mathrm{int}(\\mathcal{U}_k)) + \\mathcal{Z}_w` for
    ``k < steps`` ([alanwar2023datadriven], Alg. 5 for the set of
    :func:`consistent_coefficients`; Remark 8 for that of
    :func:`consistent_coefficients_constrained`, with or without
    :func:`~ddma.methods.matrix_zonotope_reachability.with_side_information`).

    ``basis``: the monomials the models were built with; the other arguments as in
    :func:`~ddma.methods.matrix_zonotope_reachability.reachable_sets`. Every set contains the
    exact reachable set (Thm. 4, R-0092)."""
    import time

    _check_basis(models, basis)
    Zw = noise_zonotope(W, models.shape[0])
    if int(steps) < 0:
        raise ValueError("steps must be >= 0")
    constrained = models.n_constraints > 0
    if algorithm is None:
        algorithm = models.annotations.get("algorithm", "2" if constrained else "1")
    R = _as_set(X0)
    sets = [R.to_constrained() if constrained and isinstance(R, Zonotope) else R]
    t0 = time.perf_counter()
    for k in range(int(steps)):
        sets.append(
            polynomial_reach_step(
                models, basis, sets[-1], _input_set(U, k), Zw,
                order=order, method=method, max_constraints=max_constraints,
            )
        )  # fmt: skip
    elapsed = time.perf_counter() - t0
    return DataDrivenReach(
        sets,
        models,
        guarantee=polynomial_guarantee(models, steps, Zw, basis, algorithm),
        info={
            "order": order,
            "method": method,
            "algorithm": {"1": "5", "2": "2 (polynomial)", "3": "3 (polynomial)"}[algorithm],
            "monomials": basis.names(),
            "seconds": elapsed,
        },
    )


# ----------------------------------------------------------------------------- oracle

#: numbers held at once by :meth:`PolynomialOracle.box_image` (about 80 MB)
_CHUNK = 10_000_000


class PolynomialOracle:
    """The one-step map of Alg. 5 as a successor oracle (:mod:`ddma.core.bound.oracles`): the box
    image of a cell under an input point :math:`u` is the interval hull of the
    zonotope that encloses :math:`\\mathcal{M}^p_\\Sigma h(\\text{cell} \\times \\{u\\}) +
    \\mathcal{Z}_w` by Prop. 2 (Thm. 4 with N = 1 and :math:`\\mathcal{X}_0` the cell, R-0092
    item 5), for all cells at once.

    With ``mean_value=True`` the box is cut with a second one that keeps the link between the
    monomials: for every :math:`\\Theta \\in \\mathcal{M}^p_\\Sigma` and z in the cell with
    centre c, :math:`\\Theta h(z) \\in \\Theta h(c) + \\Theta\\, Dh(\\text{cell})(z - c)` by the
    mean value theorem (R-0092 item 6; the standard mean value form of interval analysis,
    applied here by ddma, not in the source). The
    natural form of Alg. 5 bounds :math:`x - x^2` as if :math:`x` and :math:`x^2` moved
    independently, whatever the cell size; the mean value form does not."""

    name = "matrix_zonotope_polynomial"
    sources = (Citation(SOURCE, "Lemma 2, Thm. 4, Alg. 5"),)

    def __init__(self, models: MatrixZonotope, basis: MonomialBasis, W, *, mean_value=False):
        if models.n_constraints:
            raise ValueError("the oracle takes a matrix zonotope without constraints (Alg. 5)")
        _check_basis(models, basis)
        self.models = models
        self.basis = basis
        self.n = models.shape[0]
        self.W = noise_zonotope(W, self.n)
        self.mean_value = bool(mean_value)

    def box_image(self, lo, hi, u):
        """Interval hulls ``(ylo, yhi)`` of the one-step sets of the cells (k, n) under the
        input points (k, m)."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        u = np.asarray(u, float).reshape(lo.shape[0], -1)
        K = lo.shape[0]
        ylo, yhi = np.empty((K, self.n)), np.empty((K, self.n))
        cols = self.n if self.mean_value else 1
        # numbers per cell: the products with the generators, or the monomials' derivatives
        size = max(
            self.models.n_generators * self.n * cols, len(self.basis) * (self.n + u.shape[1])
        )
        step = max(1, _CHUNK // max(1, size))
        for a in range(0, K, step):
            b = slice(a, a + step)
            ylo[b], yhi[b] = self._boxes(lo[b], hi[b], u[b])
        w = np.abs(self.W.generators).sum(axis=1)
        return ylo + self.W.center - w, yhi + self.W.center + w

    def _spread(self, H):
        """:math:`\\sum_q |G_q H_k|` for a stack H of matrices (k, m_a, s): shape (k, n, s)
        (one matrix product over all generators and all k)."""
        G = self.models.generators
        q, n, m = G.shape
        k, _, s = H.shape
        flat = G.reshape(q * n, m) @ np.moveaxis(H, 1, 0).reshape(m, k * s)
        return np.moveaxis(np.abs(flat).reshape(q, n, k, s).sum(axis=0), 0, 1)

    def _boxes(self, lo, hi, u):
        """The boxes of :meth:`box_image` before the noise is added."""
        zlo, zhi = np.hstack([lo, u]), np.hstack([hi, u])
        C, G = self.models.center, self.models.generators  # (n, m_a), (q, n, m_a)
        spread = np.abs(C) + np.abs(G).sum(axis=0)
        hlo, hhi = self.basis.interval(zlo, zhi)
        hc, hr = (hlo + hhi) / 2, (hhi - hlo) / 2
        mid = hc @ C.T
        rad = self._spread(hc[:, :, None])[:, :, 0] + hr @ spread.T
        ylo, yhi = mid - rad, mid + rad
        if self.mean_value:
            c, r = (lo + hi) / 2, (hi - lo) / 2
            h0 = self.basis.evaluate(np.hstack([c, u]))
            dlo, dhi = self.basis.derivative_interval(zlo, zhi)
            Dc = ((dlo + dhi) / 2)[:, :, : self.n]  # only the states move in the cell
            Dr = ((dhi - dlo) / 2)[:, :, : self.n]
            slope = np.abs(C @ Dc) + self._spread(Dc) + spread @ Dr
            mid = h0 @ C.T
            rad = self._spread(h0[:, :, None])[:, :, 0] + np.einsum("kis,ks->ki", slope, r)
            mlo, mhi = np.maximum(ylo, mid - rad), np.minimum(yhi, mid + rad)
            # both boxes hold the image, so an empty cut is rounding (boxes of width about 0)
            ok = mlo <= mhi
            ylo, yhi = np.where(ok, mlo, ylo), np.where(ok, mhi, yhi)
        return ylo, yhi

    def assumption(self) -> Assumption:
        """What the boxes rest on: the polynomial form of the system and the noise bounds of
        :func:`polynomial_guarantee`, in one record."""
        g = polynomial_guarantee(self.models, 1, self.W, self.basis, "1")
        return Assumption(
            name="successor_boxes",
            statement="every successor of a cell lies in the interval hull of the Prop. 2 "
            "enclosure of M_Sigma^p h(cell, u) + Z_w (R-0092)"
            + (" and in its mean value form" if self.mean_value else "")
            + ", given: "
            + "; ".join(a.statement for a in g.assumptions),
            certified=False,
            parameters={a.name: copy.deepcopy(a.parameters) for a in g.assumptions},
            source=Citation(SOURCE, "Lemma 2, Thm. 4"),
        )
