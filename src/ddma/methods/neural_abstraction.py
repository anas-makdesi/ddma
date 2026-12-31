"""Certified neural approximations of a known map as abstractions (Mathiesen et al. 2025).

A network :math:`N` replaces a known function :math:`f` (a vector field or an update map)
on a box :math:`Z`: it is a *neural abstraction* with error :math:`\\varepsilon` when

.. math:: |f_j(z) - N_j(z)| \\le \\varepsilon_j \\quad \\text{for all } z \\in Z
          \\text{ and all outputs } j

([mathiesen2025certified], Def. 1; one :math:`\\varepsilon_j` per output, Remark 3). Then
every run of :math:`\\dot x = f(x, u)` or :math:`x^+ = f(x, u)` that stays in the state box
is a run of :math:`\\dot x = N(x, u) + d` or :math:`x^+ = N(x, u) + d` with
:math:`|d_j| \\le \\varepsilon_j` (eqs. (1)-(2)), so whatever is proven for the network with
that disturbance holds for the original system (R-0098). Here the network's role is to
*replace the dynamics*.

:func:`certify_error` proves the bound. On a box, :math:`f` lies between two affine
functions (its certified first-order expansion, Prop. 1) and so does each network output;
when the difference of these stays within :math:`\\varepsilon_j`, conditions (5a)-(5b) of
Thm. 1 have no solution and the box is certified. Otherwise the box is split and both halves
are tried again (Sec. 3.2), until every box is certified, a point with a larger error is
found (a counterexample), or a budget is used up. The source decides (5a)-(5b) with the
complete solver Marabou; ddma uses affine network bounds
(:meth:`ddma.methods.neural_network.NeuralNetwork.linear_bounds`, the bound propagation the
source describes in App. D.2) and splits more often instead. Both are sound: the source notes
that the choice of solver is secondary (Sec. 3.1) and that any affine bounds of :math:`f`
serve (Remark 1). The bounds of :math:`f` are an argument: :class:`TaylorBounds` (App. D.1,
from the code of :math:`f`) or :class:`JacobianMeanValueBounds` (from entrywise bounds of
its Jacobian).

:class:`NeuralAbstraction` is the result as ddma records: the system with network dynamics,
its relation to the original system, and box images of cells for grid abstractions.

Rounding: floating point, not outward rounded; a relative margin of 1e-12 is added
(a heuristic, not a proof), as in :mod:`ddma.methods.jacobian_image`. It covers rounding at the
size of the values of f and N, not cancellation inside them (``(1e8 + x) - 1e8``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Box,
    Citation,
    ContinuousTimeSystem,
    DiscreteTimeSystem,
    Guarantee,
    Method,
    ModelContainment,
    Relation,
    RelationHolds,
)
from ..core.geometry.sets import widen
from ..core.relation.relations import Equal, Identity, SameInput
from ..core.system.statespace import identity_output
from ..numerics.taylor import EnclosureError, taylor_variables
from .neural_network import LinearBounds, NeuralNetwork, _boxes

__all__ = [
    "ErrorCertificate",
    "JacobianMeanValueBounds",
    "NeuralAbstraction",
    "TaylorBounds",
    "certify_error",
]

SOURCE = "mathiesen2025certified"
DEFINITION = Citation(SOURCE, "Def. 1, eqs. (1)-(2), Remark 3")
CERTIFICATE = Citation(SOURCE, "Prop. 1, Thm. 1, Remark 1, Sec. 3.2, App. D")
NETWORK_BOUNDS = Citation("zhang2018crown", "Thm. 3.2, Cor. 3.3")
RESULT = "R-0098"

# relative margin against rounding, as in ddma.methods.jacobian_image
_MARGIN = 1e-12
# boxes narrower than this fraction of the region on every axis are not split any more
_TINY = 1e-9


class TaylorBounds:
    """Affine bounds of ``f`` (rows (k, d) to rows (k, m)) on boxes from its certified
    first-order expansion ([mathiesen2025certified], Prop. 1 and App. D.1): ``f`` is run on
    Taylor models (:mod:`ddma.numerics.taylor`), so it must be written with the NumPy
    operations listed there."""

    source = Citation(SOURCE, "Prop. 1, App. D.1")
    statement = (
        "f is the function computed by the given code and is defined on the whole region (an "
        "argument of a root is taken to be nonnegative there)"
    )

    def __init__(self, f: Callable):
        self.f = f

    def __call__(self, lo, hi) -> LinearBounds:
        """The bounds on the boxes ``[lo, hi]`` (rows)."""
        m = self.f(taylor_variables(lo, hi))
        return LinearBounds(m.linear, m.value + m.r_lo, m.linear, m.value + m.r_hi)


class JacobianMeanValueBounds:
    """Affine bounds of ``f`` on boxes from entrywise bounds ``J_lo <= Df <= J_hi`` that hold
    on the whole region: with :math:`M` the middle and :math:`R` half the width of the bounds,
    :math:`f(z) \\in f(c) + M (z - c) \\pm R |z - c|` (the mean value theorem along the segment
    from the centre c; the growth cone of [makdesi2023thesis], Def. 8 and Prop. 7). Needs no
    formula for ``f``, but the gap shrinks only linearly with the box."""

    source = Citation("makdesi2023thesis", "Def. 8, Prop. 7")

    def __init__(self, f: Callable, J_lo, J_hi):
        self.f = f
        self.J_lo, self.J_hi = np.atleast_2d(np.asarray(J_lo, float)), np.atleast_2d(J_hi)
        if self.J_lo.shape != self.J_hi.shape or np.any(self.J_lo > self.J_hi):
            raise ValueError("J_lo and J_hi need the same shape and J_lo <= J_hi")
        self.statement = "the partial derivatives of f lie in [J_lo, J_hi] on the region"

    def __call__(self, lo, hi) -> LinearBounds:
        """The bounds on the boxes ``[lo, hi]`` (rows)."""
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        v = np.asarray(self.f(c), float)
        A = 0.5 * (self.J_lo + self.J_hi) * r[:, None, :]
        gap = r @ (0.5 * (self.J_hi - self.J_lo)).T
        return LinearBounds(A, v - gap, A, v + gap)


@dataclass(frozen=True, eq=False)
class ErrorCertificate:
    """What :func:`certify_error` found.

    - ``lo``, ``hi``: the region :math:`Z`; ``epsilon`` (m,): the error bounds.
    - ``certified`` (m,): per output, the fraction of the volume of Z on which the bound is
      proven (the source's measure is their mean, :attr:`fraction`).
    - ``counterexamples``: ``(z, j, error)`` with :math:`|f_j(z) - N_j(z)| > \\varepsilon_j`,
      at most one per box: ``z`` (c, d), ``outputs`` (c,), ``errors`` (c,).
    - ``open_lo``, ``open_hi``, ``open_outputs``: boxes left undecided: the budget ran out, or
      the box shrank to rounding size around a point where the error equals the bound.
    - ``n_boxes``: boxes examined (a box counts once for each output).
    - ``n_split_f``: boxes split because the bounds of f alone were too wide.
    - ``network``: the network the bound was proven for.
    """

    lo: np.ndarray
    hi: np.ndarray
    epsilon: np.ndarray
    certified: np.ndarray
    counterexamples: np.ndarray
    outputs: np.ndarray
    errors: np.ndarray
    open_lo: np.ndarray
    open_hi: np.ndarray
    open_outputs: np.ndarray
    n_boxes: int
    n_split_f: int
    network: NeuralNetwork | None = None
    bounds_source: Citation | None = None
    bounds_statement: str = ""

    @property
    def holds(self) -> bool:
        """The bound is proven on all of Z for every output."""
        covered = bool(np.all(self.certified > 1 - 1e-9))
        return covered and not self.outputs.size and not self.open_outputs.size

    @property
    def fraction(self) -> float:
        """Mean over the outputs of the certified fraction of the volume ("certified [%]"
        of the source's Table 1)."""
        return float(np.mean(self.certified))

    def guarantee(self) -> Guarantee:
        """The certified bound as a claim: N + [-eps, eps] contains f on Z."""
        if not self.holds:
            raise ValueError(
                f"the error bound is not proven: {self.outputs.size} counterexamples, "
                f"{self.open_outputs.size} undecided boxes, {100 * self.fraction:.4g} % certified"
            )
        return Guarantee(
            ModelContainment(),
            assumptions=(
                Assumption(
                    "bounds_of_f",
                    self.bounds_statement,
                    parameters={"lo": self.lo.tolist(), "hi": self.hi.tolist()},
                    source=self.bounds_source,
                ),
            ),
            sources=(DEFINITION, CERTIFICATE, NETWORK_BOUNDS),
            results=(RESULT,),
            note="|f - N| <= epsilon on the region only; floating point, not outward rounded",
        )

    def __repr__(self) -> str:
        eps = np.array2string(self.epsilon, precision=4, separator=", ")
        return (
            f"ErrorCertificate({'holds' if self.holds else 'does not hold'}, epsilon={eps}, "
            f"certified {100 * self.fraction:.4g} %, "
            f"{self.outputs.size} counterexamples, {self.open_outputs.size} undecided, "
            f"{self.n_boxes} boxes)"
        )


def _halves(lo, hi, axis):
    """The two halves of each box along its ``axis``."""
    q = np.arange(len(lo))
    mid = 0.5 * (lo[q, axis] + hi[q, axis])
    hi1, lo2 = hi.copy(), lo.copy()
    hi1[q, axis] = mid
    lo2[q, axis] = mid
    return (lo, hi1), (lo2, hi)


def _bounds_or_split(bounds, lo, hi, m):
    """``bounds(lo, hi)``, with bounds of infinite width on the boxes where the enclosure of
    an argument leaves a function's domain: these boxes are split."""
    try:
        return bounds(lo, hi)
    except EnclosureError:
        n, d = lo.shape
        if n == 1:
            A, inf = np.zeros((1, m, d)), np.full((1, m), np.inf)
            return LinearBounds(A, -inf, A, inf)
        k = n // 2
        a = _bounds_or_split(bounds, lo[:k], hi[:k], m)
        b = _bounds_or_split(bounds, lo[k:], hi[k:], m)
        return LinearBounds(
            np.concatenate([a.A_lo, b.A_lo]),
            np.concatenate([a.b_lo, b.b_lo]),
            np.concatenate([a.A_hi, b.A_hi]),
            np.concatenate([a.b_hi, b.b_hi]),
        )


def _gap(F, q, j):
    g = (F.b_hi - F.b_lo)[q, j]
    return np.where(np.isfinite(g), g, np.inf)


def _axis_for_f(bounds, lo, hi, j, gap):
    """The axis whose halving narrows the bounds of f_j most (the source probes the
    expansion's error along each axis, Sec. 3.2). When no halving helps at once (a slope
    that is infinite at the centre), the axis that changes the gap most."""
    n, d = lo.shape
    q = np.arange(n)
    worst = np.empty((n, d))
    for i in range(d):
        a, b = _halves(lo, hi, np.full(n, i))
        worst[:, i] = np.maximum(_gap(bounds(*a), q, j), _gap(bounds(*b), q, j))
    best = worst.argmin(axis=1)
    stuck = ~(worst.min(axis=1) < 0.999 * gap)
    if np.any(stuck):
        with np.errstate(invalid="ignore"):
            change = np.nan_to_num(np.abs(worst - gap[:, None]), nan=0.0, posinf=0.0)
        flat = change.max(axis=1) == 0
        pick = np.where(flat, (hi - lo).argmax(axis=1), change.argmax(axis=1))
        best = np.where(stuck, pick, best)
    return best


def certify_error(
    f: Callable,
    network: NeuralNetwork,
    lo,
    hi,
    epsilon=None,
    *,
    bounds: Callable | None = None,
    slack: float = 0.1,
    cells: int = 1,
    max_boxes: int = 1_000_000,
    batch: int = 512,
) -> ErrorCertificate:
    """Prove :math:`|f_j - N_j| \\le \\varepsilon_j` on the box ``[lo, hi]`` by splitting
    ([mathiesen2025certified], Thm. 1 and Sec. 3.2; see the module docstring).

    Parameters
    ----------
    f : the known function, rows (k, d) to rows (k, m).
    network : the approximation, d inputs and m outputs.
    epsilon : the bound to prove, a number or one per output. None: find one. The bound
        then starts from the errors at the box corners and centres met on the way and grows
        whenever a larger error is met; the result is proven and is at most ``1 + slack``
        times the largest error found, per output (or 1e-11 times the size of the values,
        for a network that equals f). The source fixes the bound and mentions a search for
        the best one without an algorithm (Remark 2).
    bounds : ``(lo, hi) -> LinearBounds`` of f on boxes (default ``TaylorBounds(f)``).
    cells : start from a uniform grid of this many cells per axis.
    max_boxes : budget of examined boxes; what is left is returned as undecided.
    batch : boxes handled at once.

    A box with a counterexample is not split further, as in the source.
    """
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    d, m = network.n_in, network.n_out
    _boxes(lo, hi, d)
    if np.any(lo >= hi):
        raise ValueError("the region needs lo < hi on every axis")
    if int(cells) < 1:
        raise ValueError("cells must be at least 1")
    user = TaylorBounds(f) if bounds is None else bounds

    def bounds(a, b):
        return _bounds_or_split(user, a, b, m)

    find = epsilon is None
    if find:
        if not slack > 0:
            raise ValueError("slack must be positive")
        eps = np.zeros(m)
    else:
        eps = np.broadcast_to(np.asarray(epsilon, float), (m,)).copy()
        if np.any(~(eps > 0)):
            raise ValueError("epsilon must be positive")

    def error(z):
        v = np.asarray(f(z), float)
        if v.shape != (len(z), m):
            raise ValueError(f"f must return shape {(len(z), m)}, got {v.shape}")
        if not np.all(np.isfinite(v)):
            raise ValueError("f is not finite at a point of the region")
        return np.abs(v - network(z))

    ax = [np.linspace(lo[i], hi[i], int(cells) + 1) for i in range(d)]
    idx = np.stack(np.meshgrid(*[np.arange(int(cells))] * d, indexing="ij"), -1).reshape(-1, d)
    L = np.stack([ax[i][idx[:, i]] for i in range(d)], axis=1)
    H = np.stack([ax[i][idx[:, i] + 1] for i in range(d)], axis=1)
    J = np.repeat(np.arange(m), len(L))
    L, H = np.tile(L, (m, 1)), np.tile(H, (m, 1))
    # volumes as fractions of the region, so that they add up to 1 per output
    width = hi - lo
    first = np.abs(network.weights[0]).sum(axis=0)
    done = np.zeros(m)
    cex_z, cex_j, cex_e, left = [], [], [], []
    n_boxes = n_split_f = 0
    if find:  # a first bound: the errors at the centres of the starting boxes
        e = error(0.5 * (L + H))
        size = np.max(np.abs(np.stack(network.box_bounds(lo[None], hi[None]))), axis=(0, 1))
        # never below what rounding leaves of an exact network
        eps = np.maximum((1 + slack) * e.max(axis=0), 10 * _MARGIN * (1 + size))
    while len(J) and n_boxes < max_boxes:
        a, b, j = L[-batch:], H[-batch:], J[-batch:]
        L, H, J = L[:-batch], H[:-batch], J[:-batch]
        n_boxes += len(j)
        split = np.ones(len(j), bool)
        axis = np.zeros(len(j), int)
        F = bounds(a, b)
        gap = _gap(F, np.arange(len(j)), j)
        wide = gap > eps[j]
        if wide.any():
            n_split_f += int(wide.sum())
            axis[wide] = _axis_for_f(bounds, a[wide], b[wide], j[wide], gap[wide])
        s = np.flatnonzero(~wide)
        if s.size:
            A, B, o = a[s], b[s], j[s]
            c, r = 0.5 * (A + B), 0.5 * (B - A)
            N = network._output_bounds(o, c, r)
            up = F.A_hi[s, o] - N.A_lo[:, 0]  # slope of (bound above f_j) - (bound below N_j)
            dn = F.A_lo[s, o] - N.A_hi[:, 0]
            size = np.abs(F.b_hi[s, o]) + np.abs(F.A_hi[s, o]).sum(-1)
            top = F.b_hi[s, o] - N.b_lo[:, 0] + np.abs(up).sum(-1)
            bot = F.b_lo[s, o] - N.b_hi[:, 0] - np.abs(dn).sum(-1)
            ok = np.maximum(top, -bot) + _MARGIN * (1 + size) <= eps[o]
            np.add.at(done, o[ok], np.prod((B - A)[ok] / width, axis=1))
            # the points where the bounds of the difference are largest, and the centre
            k = np.arange(s.size)
            pts = np.stack([c, c + r * np.sign(up), c - r * np.sign(dn)])
            err = np.stack([error(p)[k, o] for p in pts])
            worst = err.argmax(axis=0)
            err = err[worst, k]
            if find:
                # raised a little early, so that boxes shrinking to the worst point end
                late = ~ok & (err > (1 + 0.5 * slack) / (1 + slack) * eps[o])
                np.maximum.at(eps, o[late], (1 + slack) * err[late])
                bad = np.zeros(s.size, bool)
            else:
                bad = ~ok & (err > eps[o])
                cex_z.append(pts[worst, k][bad])
                cex_j.append(o[bad])
                cex_e.append(err[bad])
            split[s[ok | bad]] = False
            # split where the difference is steep and the two bounds of the network differ;
            # with a small weight, where the network itself is steep and where its first
            # layer varies most (there the constant part of the gap comes from): without
            # these the search can halve a box for ever along an axis that does not matter
            above = (top > -bot)[:, None]
            vary = first * r
            vary *= (N.b_hi - N.b_lo) / np.maximum(vary.sum(axis=1, keepdims=True), 1e-300)
            axis[s] = (
                np.where(above, np.abs(up), np.abs(dn))
                + np.abs(N.A_hi[:, 0] - N.A_lo[:, 0])
                + 0.1 * np.where(above, np.abs(N.A_lo[:, 0]), np.abs(N.A_hi[:, 0]))
                + 0.1 * vary
            ).argmax(axis=1)
        # a box down to rounding size sits where the error equals the bound: left undecided
        tiny = split & (((b - a) / width).max(axis=1) < _TINY)
        if tiny.any():
            left.append((a[tiny], b[tiny], j[tiny]))
            split &= ~tiny
        one, two = _halves(a[split], b[split], axis[split])
        L, H = np.vstack([L, one[0], two[0]]), np.vstack([H, one[1], two[1]])
        J = np.concatenate([J, j[split], j[split]])
    if left:
        L = np.vstack([L, *(p[0] for p in left)])
        H = np.vstack([H, *(p[1] for p in left)])
        J = np.concatenate([J, *(p[2] for p in left)])
    z = np.vstack(cex_z) if cex_z else np.zeros((0, d))
    return ErrorCertificate(
        lo, hi, eps, np.minimum(done, 1.0), z,
        np.concatenate(cex_j) if cex_j else np.zeros(0, int),
        np.concatenate(cex_e) if cex_e else np.zeros(0),
        L, H, J, n_boxes, n_split_f, network,
        getattr(user, "source", None), getattr(user, "statement", ""),
    )  # fmt: skip


def _covers(outer, inner) -> bool:
    return (
        isinstance(outer, Box)
        and bool(np.all(outer.lo <= inner.lo))
        and bool(np.all(outer.hi >= inner.hi))
    )


class NeuralAbstraction:
    """The system with network dynamics that stands for :math:`x^+ \\in f(x, u) + W` or
    :math:`\\dot x \\in f(x, u) + W` ([mathiesen2025certified], Def. 1, eqs. (1)-(2); R-0098).

    Parameters
    ----------
    network : :math:`N(z)`, :math:`z = (x, u)`, one output per state.
    certificate : the proven :class:`ErrorCertificate` on :math:`Z = X \\times U`; one that
        does not hold is refused.
    continuous : N replaces a vector field (True) or an update map (False).
    w_lo, w_hi : the additive disturbance box W of the original system, added to the error
        [elementary].

    It offers the map-level model contract (``box_bounds``, with the error and W) and, in
    discrete time, the successor oracle of :func:`ddma.core.bound.oracles.build_oracle_abstraction`
    (``box_image``, ``assumption``), so every grid synthesis of ddma runs on it.
    """

    name = "ddma.neural_abstraction"
    sources = (DEFINITION, CERTIFICATE, NETWORK_BOUNDS)

    def __init__(
        self, network, certificate: ErrorCertificate, *, continuous=False, w_lo=0.0, w_hi=0.0
    ):
        self.guarantee = certificate.guarantee()  # refuses an unproven bound
        own = certificate.network
        if own is not network and not (own is not None and own.to_dict() == network.to_dict()):
            raise ValueError("the certificate was made for another network")
        n = network.n_out
        if network.n_in < n or certificate.lo.size != network.n_in:
            raise ValueError("the network must map (x, u) to one value per state")
        if certificate.epsilon.size != n:
            raise ValueError("the certificate belongs to a network with other outputs")
        self.network, self.certificate = network, certificate
        self.epsilon = certificate.epsilon
        self.continuous = bool(continuous)
        #: relative margin against rounding of :meth:`box_bounds`
        self.margin = _MARGIN
        self.w_lo = np.broadcast_to(np.asarray(w_lo, float), (n,)).copy()
        self.w_hi = np.broadcast_to(np.asarray(w_hi, float), (n,)).copy()
        if np.any(self.w_lo > self.w_hi):
            raise ValueError("w_lo must be <= w_hi")
        self.n_x, self.n_u = n, network.n_in - n
        self.X = Box(certificate.lo[:n], certificate.hi[:n])
        self.U = Box(certificate.lo[n:], certificate.hi[n:]) if self.n_u else None

    @property
    def disturbance(self) -> Box:
        """:math:`[-\\varepsilon, \\varepsilon] + W`, the disturbance of the network system."""
        return Box(self.w_lo - self.epsilon, self.w_hi + self.epsilon)

    def _inside(self, z_lo, z_hi):
        lo, hi = self.certificate.lo, self.certificate.hi
        tol = 1e-12 * np.maximum(np.abs(lo), np.abs(hi))  # rounding of a grid's corners
        if np.any(z_lo < lo - tol) or np.any(z_hi > hi + tol):
            raise ValueError("a box leaves the region on which the error bound is proven")

    def box_bounds(self, z_lo, z_hi) -> tuple:
        """Rows ``(lo, hi)`` containing :math:`f(z) + w` for z in the boxes and w in W (the
        contract :class:`ddma.core.IntervalMap`). The boxes must lie in the certified
        region."""
        z_lo, z_hi = _boxes(z_lo, z_hi, self.network.n_in)
        self._inside(z_lo, z_hi)
        lo, hi = self.network.box_bounds(z_lo, z_hi)
        D = self.disturbance
        lo, hi = lo + D.lo, hi + D.hi
        return widen(lo, hi, _MARGIN)

    def linear_bounds(self, lo, hi) -> LinearBounds:
        """Affine functions below and above every value of :math:`f(z) + w`, z in the box and w
        in W, on boxes in the certified region: those of the network minus and plus the error
        (what :func:`ddma.methods.inclusion_tube.inclusion_tube` reads)."""
        lo, hi = _boxes(lo, hi, self.network.n_in)
        self._inside(lo, hi)
        B, D = self.network.linear_bounds(lo, hi), self.disturbance
        return LinearBounds(B.A_lo, B.b_lo + D.lo, B.A_hi, B.b_hi + D.hi)

    def box_image(self, lo, hi, u) -> tuple:
        """``(ylo, yhi)`` containing every successor of the cells ``[lo, hi]`` (k, n_x) under
        the input points ``u`` (the contract :class:`ddma.core.bound.oracles.SuccessorOracle`)."""
        if self.continuous:
            raise ValueError("box images are one-step images: the network is a vector field")
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        u = np.broadcast_to(np.atleast_2d(np.asarray(u, float)), (len(lo), self.n_u))
        return self.box_bounds(np.hstack([lo, u]), np.hstack([hi, u]))

    def assumption(self) -> Assumption:
        """What the images rest on: the certified error."""
        return Assumption(
            "neural_approximation_error",
            "|f_j(x, u) - N_j(x, u)| <= epsilon_j on X x U, proven by box splitting; "
            + self.certificate.bounds_statement,
            parameters={"epsilon": self.epsilon.tolist(), "n_boxes": self.certificate.n_boxes},
            source=CERTIFICATE,
            results=(RESULT,),
        )

    def system(self, name: str = "neural abstraction"):
        """:math:`x^+ = N(x, u) + d` or :math:`\\dot x = N(x, u) + d` with d in
        :attr:`disturbance` (eqs. (1)-(2)), on the state set X. In continuous time d varies
        along a run (:math:`d = f - N` at the current state), so a sampled version that holds
        d constant over a period (``discretize``) does not contain the original runs."""

        def rhs(x, u, d):
            return self.network(np.hstack([x, u]) if self.n_u else x) + d

        cls = ContinuousTimeSystem if self.continuous else DiscreteTimeSystem
        U = self.U if self.n_u else Box(np.zeros(0), np.zeros(0))
        return cls(rhs, self.X, U, disturbance=self.disturbance, name=name)

    def as_abstraction(self, concrete) -> Abstraction:
        """The :class:`ddma.core.Abstraction` from ``concrete`` (a system record with the
        dynamics f that was certified, additive disturbance in W, state set X) to
        :meth:`system`: :math:`T_{net} \\preceq_{AS} T` with the identity relation, equal
        outputs and the same inputs (R-0098). It speaks about runs while they stay in X.
        That the concrete dynamics are the certified ones, with a disturbance in W, is
        recorded as an assumption, not checked."""
        want = ContinuousTimeSystem if self.continuous else DiscreteTimeSystem
        if not isinstance(concrete, want):
            raise TypeError(f"the concrete system must be a {want.__name__}")
        if concrete.output_map not in (None, identity_output):
            raise ValueError("the concrete output map must be H(x) = x")
        S = concrete.state_space
        if not (isinstance(S, Box) and np.array_equal(S.lo, self.X.lo)
                and np.array_equal(S.hi, self.X.hi)):  # fmt: skip
            raise ValueError("the concrete state set must be the certified state box X")
        if concrete.n_u != self.n_u:
            raise ValueError("the concrete system has another number of inputs")
        if self.n_u and not _covers(concrete.input_space, self.U):
            raise ValueError("the concrete input set must be a box that contains the certified U")
        relation = Relation(
            "alternating_simulation", left="abstract", output_match=Equal(),
            witness=Identity(), interface=SameInput(),
        )  # fmt: skip
        g = Guarantee(
            RelationHolds(relation),
            assumptions=(
                self.assumption(),
                Assumption(
                    "certified_dynamics",
                    "the concrete dynamics are the certified f plus a disturbance in [w_lo, w_hi]",
                    parameters={"w_lo": self.w_lo.tolist(), "w_hi": self.w_hi.tolist()},
                ),
            ),
            sources=(DEFINITION,),
            results=(RESULT,),
            depends_on=(self.guarantee,),
            note="for runs while they stay in X, where the error bound is proven",
        )
        method = Method(
            self.name,
            sources=self.sources,
            parameters={
                "hidden": list(self.network.hidden),
                "slope": self.network.slope,
                "epsilon": self.epsilon.tolist(),
            },
        )
        return Abstraction(concrete, self.system(), relation, (g,), method)

    def __repr__(self) -> str:
        eps = np.array2string(self.epsilon, precision=4, separator=", ")
        kind = "continuous" if self.continuous else "discrete"
        return f"NeuralAbstraction({self.network!r}, epsilon={eps}, {kind} time)"
