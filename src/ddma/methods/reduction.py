"""Reduced-order models as abstractions: balanced truncation with a peak error bound.

A stable linear system :math:`T_c` (state dimension :math:`n`) is replaced by a reduced
linear system :math:`T_a` of order :math:`k < n` obtained by balanced truncation, and the two
are related by an approximate bisimulation whose precision is a bound :math:`\\varepsilon` on the
output error :math:`|y(t) - y_r(t)|` at all times (componentwise, one entry per output),
when both systems receive the same input in a box :math:`U` and start from paired initial
states :math:`x_r(0) = W^\\top x(0)`, :math:`x(0) \\in X_0`.

Sources and status
------------------

(Tran et al. write :math:`\\delta` for the error bound; ddma writes :math:`\\varepsilon`, the
precision of the relation, and keeps :math:`\\delta` for the probability error of stochastic
relations, as on the Concepts page.)

- Balanced truncation and the output abstraction: Tran, Nguyen, Xiang and Johnson 2017
  ([tran2017order], Sec. 3.1, Def. 3, Prop. 1), continuous time. Their error bound is
  :math:`\\varepsilon_i = e_{1,i} + e_{2,i}` with :math:`e_1` from Thm. 1 (initial states) and
  :math:`e_2` from Thm. 3 (inputs, :math:`2 \\sum_{j > k} (2j - 1) \\sigma_j \\|u\\|_\\infty`,
  quoted there from Obinata and Anderson; ddma did not read that source and uses by default
  the larger published constant :math:`4j - 3` of Lam and Anderson 1992 [lam1992l1],
  Cor. 3.1).
  :func:`tran2017_bound` implements it, with Thm. 1 **corrected**: the printed statement
  lacks a square root that its proof and Table 4 have (literature errata).
- Which relation the bound gives: a peak (all-time) bound with shared inputs makes the
  jointly reachable pairs an approximate bisimulation and an approximate alternating
  simulation (R-0030, new, reviewed; Tran's Prop. 1 asserts the bisimulation without
  stating the relation). In continuous time R-0030 applies to the systems sampled at any
  period with curve-valued inputs: the bound holds at every time, so at every sample.
- Discrete time: the same construction with the discrete Lyapunov equations (the
  discrete-time analogue of [tran2017order] Sec. 3.1; ddma uses no a priori property of it:
  stability of the reduced model is checked, and the bound is computed afterwards). The
  bound :func:`peak_error_bound` sums the error impulse response exactly up to a step
  :math:`K` and bounds the rest with a Lyapunov decay rate [elementary]; it is far tighter
  than the a priori bound and works for any reduced model, not only balanced truncation.

The energy (:math:`H_\\infty`, :math:`2 \\sum_{j > k} \\sigma_j`) bound of balanced truncation
gives a different relation (a summed simulation function, not a pointwise one); it is not
implemented here, and nothing in this module rules it out.

Floating-point rounding is not certified (Lyapunov equations, eigenvalues and sums are
computed in double precision): every guarantee lists this as an uncertified assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import scipy.linalg as la

from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation, SameInput
from ..core.system.statespace import (
    LinearSystem,
    _FeedthroughOutput,
    _LinearOutput,
    identity_output,
)
from ..core.system.timedomain import is_continuous_time

__all__ = [
    "BalancedTruncation",
    "PeakErrorBound",
    "balanced_truncation",
    "peak_error_bound",
    "error_range",
    "tran2017_bound",
    "hankel_singular_values",
    "BoxImage",
]

TRAN = "tran2017order"
LAM = "lam1992l1"


# ----------------------------------------------------------------------------- helpers


def _ct(system) -> bool:
    return is_continuous_time(system.time)


def _check_plain(system) -> None:
    if not isinstance(system, LinearSystem):
        raise TypeError("balanced truncation needs a LinearSystem")
    if system.n_w:
        raise NotImplementedError("a disturbance input (E w) is not supported yet")
    if np.any(system.c):
        raise NotImplementedError("an affine term c is not supported yet")
    if system.B.shape[1] == 0:
        raise ValueError("the system has no input")
    om = system.output_map
    built = isinstance(om, (_LinearOutput, _FeedthroughOutput))
    if not (om is None or om is identity_output or built):
        raise NotImplementedError(
            "the system has its own output map; balanced truncation needs y = C x + D u"
        )
    if system.measurement_noise is not None:
        raise NotImplementedError("measurement noise is not supported yet")


def _stable(A, ct: bool) -> bool:
    ev = la.eigvals(A)
    return bool(np.max(ev.real) < 0) if ct else bool(np.max(np.abs(ev)) < 1)


def _gramians(A, B, C, ct: bool):
    """Controllability and observability Gramians (continuous: A P + P A^T + B B^T = 0;
    discrete: A P A^T - P + B B^T = 0), symmetrised."""
    if ct:
        P = la.solve_continuous_lyapunov(A, -B @ B.T)
        Q = la.solve_continuous_lyapunov(A.T, -C.T @ C)
    else:
        P = la.solve_discrete_lyapunov(A, B @ B.T)
        Q = la.solve_discrete_lyapunov(A.T, C.T @ C)
    return (P + P.T) / 2, (Q + Q.T) / 2


def _factor(G):
    """A square factor L with G = L L^T (eigenvalues below zero, rounding, set to zero)."""
    w, V = la.eigh(G)
    return V * np.sqrt(np.clip(w, 0.0, None))


def hankel_singular_values(system) -> np.ndarray:
    """The Hankel singular values :math:`\\sigma_1 \\ge \\dots \\ge \\sigma_n` of a stable
    :class:`ddma.core.LinearSystem`: the square roots of the eigenvalues of the product of
    its Gramians ([tran2017order], Sec. 3.1), computed as the singular values of
    :math:`L_o^\\top L_c` with :math:`P = L_c L_c^\\top`, :math:`Q = L_o L_o^\\top`."""
    _check_plain(system)
    ct = _ct(system)
    if not _stable(system.A, ct):
        raise ValueError("the system is not asymptotically stable")
    P, Q = _gramians(system.A, system.B, system.C, ct)
    return la.svd(_factor(Q).T @ _factor(P), compute_uv=False)


@dataclass(frozen=True, eq=False)
class BoxImage:
    """The image :math:`\\{G x : x \\in X_0\\}` of a box under a matrix :math:`G`
    (:math:`k \\times n`): the abstract initial set :math:`W^\\top X_0` of a reduced model.
    Capabilities: ``dim``, ``contains`` (a linear feasibility problem), ``box_hull``,
    ``sample``."""

    G: np.ndarray
    box: Box

    @property
    def dim(self) -> int:
        """The dimension k."""
        return int(self.G.shape[0])

    def box_hull(self) -> Box:
        """The smallest box containing the image (interval arithmetic, exact for one matrix)."""
        c, r = (self.box.lo + self.box.hi) / 2, (self.box.hi - self.box.lo) / 2
        mid, rad = self.G @ c, np.abs(self.G) @ r
        return Box(mid - rad, mid + rad)

    def contains(self, x, tol: float = 1e-9):
        """Whether ``x`` (or each row) is :math:`G x_0` for some :math:`x_0` in the box."""
        from ..numerics._linprog import linprog_twice

        X = np.atleast_2d(np.asarray(x, dtype=float))
        out = []
        for row in X:
            res = linprog_twice(
                np.zeros(self.G.shape[1]), A_eq=self.G, b_eq=row,
                bounds=list(zip(self.box.lo, self.box.hi)),
            )  # fmt: skip
            out.append(bool(res.status == 0 and np.allclose(self.G @ res.x, row, atol=tol)))
        return out[0] if np.ndim(x) == 1 else np.array(out)

    def sample(self, rng, n: int):
        """``n`` images of uniform points of the box."""
        return self.box.sample(rng, n) @ self.G.T

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "box_image", "G": self.G.tolist(), "box": self.box.to_dict()}


# ----------------------------------------------------------------------------- reduction


@dataclass(frozen=True, eq=False)
class PeakErrorBound:
    """A bound on the output error of a reduced model, for every time and every input.

    - ``epsilon``: one bound per output, :math:`|y_i(t) - y_{r,i}(t)| \\le \\varepsilon_i`;
    - ``initial_part``, ``input_part``: its two terms (states and constant input part,
      varying input part), :math:`\\varepsilon = ` ``initial_part + input_part``;
    - ``method``: ``"exact_sum"`` or ``"tran2017"``;
    - ``X0``, ``U``: the boxes of initial states and inputs it holds for;
    - ``steps``, ``tail``: for ``exact_sum``, the number of exact terms and the bound used
      for the rest (per output);
    - ``sources``, ``results``, ``note``: where it comes from.
    """

    epsilon: np.ndarray
    initial_part: np.ndarray
    input_part: np.ndarray
    method: str
    X0: Any
    U: Any
    steps: int = 0
    tail: Any = None
    sources: tuple = ()
    results: tuple = ()
    note: str = ""
    assumptions: tuple = ()
    truncation: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "peak_error_bound",
            "epsilon": np.asarray(self.epsilon).tolist(),
            "initial_part": np.asarray(self.initial_part).tolist(),
            "input_part": np.asarray(self.input_part).tolist(),
            "method": self.method,
            "steps": int(self.steps),
            "sources": [s.to_dict() for s in self.sources],
            "results": list(self.results),
            "note": self.note,
        }


@dataclass(frozen=True, eq=False)
class BalancedTruncation:
    """The result of :func:`balanced_truncation`.

    - ``concrete``: the full-order system; ``reduced``: the order-``order`` system
      :math:`x_r^+ = A_r x_r + B_r u` (or :math:`\\dot x_r`), :math:`y_r = C_r x_r + D u`,
      with :math:`A_r = W^\\top A V`, :math:`B_r = W^\\top B`, :math:`C_r = C V`;
    - ``W``, ``V`` (both :math:`n \\times k`, :math:`W^\\top V = I`): the projection,
      :math:`x_r = W^\\top x` pairs initial states (:meth:`pairing`), and :math:`V x_r`
      approximates :math:`x`; they are the first :math:`k` rows of the balancing
      transformation :math:`H` and columns of :math:`H^{-1}` ([tran2017order], Sec. 3.1,
      :math:`S H` and the reduced matrices of eq. (2));
    - ``hsv``: all Hankel singular values of the full system.
    """

    concrete: Any
    reduced: Any
    order: int
    hsv: np.ndarray
    W: np.ndarray
    V: np.ndarray
    _full: tuple = field(default=(), repr=False)

    @property
    def continuous(self) -> bool:
        """True for a continuous-time pair."""
        return _ct(self.concrete)

    def pairing(self, x0) -> np.ndarray:
        """The paired initial state :math:`x_r(0) = W^\\top x(0)` (rows of ``x0`` allowed)."""
        return np.asarray(x0, dtype=float) @ self.W

    def error_system(self):
        """:math:`(\\bar A, \\bar B, \\bar C)` with state :math:`(x, x_r)`: block-diagonal
        :math:`\\bar A = \\mathrm{diag}(A, A_r)`, :math:`\\bar B = (B; B_r)`,
        :math:`\\bar C = (C, -C_r)`; its output is :math:`y - y_r` (the feedthrough cancels)."""
        c, r = self.concrete, self.reduced
        return (
            la.block_diag(c.A, r.A),
            np.vstack([c.B, r.B]),
            np.hstack([c.C, -r.C]),
        )

    def peak_error_bound(self, X0=None, U=None, **options) -> PeakErrorBound:
        """:func:`peak_error_bound` of this pair."""
        return peak_error_bound(self, X0, U, **options)

    def as_abstraction(self, X0=None, U=None, bound: PeakErrorBound | None = None, **options):
        """The :class:`ddma.core.Abstraction` from the full system to the reduced one: an
        approximate bisimulation with the same input on both sides, componentwise precision
        :math:`\\varepsilon` (:class:`ddma.core.Distance`), on the pairs reachable from
        :math:`(x_0, W^\\top x_0)`, :math:`x_0 \\in X_0`, under inputs in ``U``.

        The relation is new, reviewed (R-0030, Thm. 1 and Cor. 2; Tran et al. 2017, Prop. 1
        states the bisimulation without the relation). The abstract initial set is
        :math:`W^\\top X_0` (the pairing is onto it); the relation is not computable as a set,
        so ``witness`` is None. ``bound`` defaults to :func:`peak_error_bound` with
        ``options``.
        """
        if bound is None:
            bound = self.peak_error_bound(X0, U, **options)
        else:
            if bound.truncation is not self:
                raise ValueError("the bound was computed for another truncation")
            if X0 is not None or U is not None or options:
                raise ValueError("give either a bound or X0, U and options, not both")
        ss = self.concrete.state_space
        unbounded = (
            isinstance(ss, Box) and np.all(np.isneginf(ss.lo)) and np.all(np.isposinf(ss.hi))
        )
        if not unbounded:
            raise ValueError(
                "the concrete state space must be all of R^n: R-0030 needs every input enabled "
                "in every state, which a bounded state space does not give"
            )
        # the two systems as the relation sees them: inputs in U, X0 and its image W^T X0
        concrete = replace(self.concrete, input_space=bound.U, initial=bound.X0)
        reduced = replace(
            self.reduced, input_space=bound.U, initial=BoxImage(self.W.T.copy(), bound.X0)
        )
        relation = Relation(
            "simulation",
            left="concrete",
            output_match=Distance(),
            precision=Precision(np.asarray(bound.epsilon, dtype=float)),
            witness=None,
            interface=SameInput(),
            two_sided=True,
        )
        assumptions = _assumptions(self, bound)
        rel_sources = (Citation(TRAN, "Def. 3, Def. 7, Prop. 1"),) + tuple(bound.sources)
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            sources=rel_sources,
            results=("R-0030",) + tuple(bound.results),
            note=(
                "peak output error bound with shared inputs => approximate bisimulation on "
                "the jointly reachable pairs (R-0030 Thm. 1, Cor. 2; new, reviewed). " + bound.note
            ),
        )
        g_err = Guarantee(
            ErrorBound(metric="|y_i - y_r,i| for all times, per output", value=bound.epsilon),
            assumptions=assumptions,
            sources=tuple(bound.sources),
            results=tuple(bound.results),
            note=bound.note,
        )
        method = Method(
            "ddma.reduction.balanced_truncation",
            sources=(Citation(TRAN, "Sec. 3.1"),),
            parameters={
                "order": self.order,
                "bound": bound.method,
                "time": "continuous" if self.continuous else "discrete",
            },
        )
        return Abstraction(concrete, reduced, relation, (g_rel, g_err), method)


def _assumptions(bt: BalancedTruncation, bound: PeakErrorBound) -> tuple:
    X0, U = bound.X0, bound.U
    out = [
        Assumption(
            "stable",
            "A and A_r asymptotically stable (checked numerically)",
            parameters={"order": bt.order},
        ),
        Assumption(
            "initial_pairing",
            "x(0) in X0 and x_r(0) = W^T x(0); the abstract initial set is W^T X0",
            parameters={"X0_lo": X0.lo, "X0_hi": X0.hi},
        ),
        Assumption(
            "shared_inputs",
            "both systems receive the same input, with values in U"
            + (" (measurable signals)" if bt.continuous else ""),
            parameters={"U_lo": U.lo, "U_hi": U.hi},
        ),
        Assumption(
            "floating_point",
            "Lyapunov equations, eigenvalues and sums computed in floating point; "
            "rounding errors are not bounded (Tran Thm. 1 also accepts a balanced A~ + A~^T "
            "whose largest eigenvalue is positive within 1e-8 max|A~|)",
            certified=False,
        ),
    ]
    out.extend(bound.assumptions)
    if bt.continuous:
        out.append(
            Assumption(
                "continuous_time",
                "the bound holds at every time; as a relation between transition systems it "
                "is read on the systems sampled at any period, inputs being curves on one "
                "sampling interval (R-0030, which is stated in discrete time)",
                results=("R-0030",),
            )
        )
    return tuple(out)


def balanced_truncation(system, order: int) -> BalancedTruncation:
    """Balanced truncation of a stable :class:`ddma.core.LinearSystem` to ``order`` states
    ([tran2017order], Sec. 3.1, continuous time; discrete time with the discrete Lyapunov
    equations).

    Computed by the square-root form: with Gramian factors :math:`P = L_c L_c^\\top`,
    :math:`Q = L_o L_o^\\top` and the SVD :math:`L_o^\\top L_c = U \\Sigma Z^\\top`,
    :math:`W = L_o U_k \\Sigma_k^{-1/2}`, :math:`V = L_c Z_k \\Sigma_k^{-1/2}`. These are the
    first :math:`k` rows of a balancing transformation and the first :math:`k` columns of its
    inverse, so :math:`(A_r, B_r, C_r)` is the truncation of [tran2017order] eq. (2) up to the
    signs of the states. In continuous time the Gramians of the reduced system are both
    :math:`\\Sigma_k` (the leading blocks of the balanced Lyapunov equations) [elementary;
    checked by the tests]; in discrete time they are not in general, and stability of the
    reduced system is not guaranteed a priori, so ddma checks it. The full system needs no
    full-rank Gramians. Requires
    :math:`\\sigma_k > 0`; the reduced system keeps the feedthrough :math:`D`, the time
    domain, the input space and the output space of ``system``.
    """
    _check_plain(system)
    ct = _ct(system)
    A, B, C = system.A, system.B, system.C
    n = A.shape[0]
    if not 1 <= int(order) < n:
        raise ValueError(f"order must lie in 1..{n - 1}")
    k = int(order)
    if not _stable(A, ct):
        raise ValueError("the system is not asymptotically stable")
    P, Q = _gramians(A, B, C, ct)
    Lc, Lo = _factor(P), _factor(Q)
    Uo, s, Zt = la.svd(Lo.T @ Lc)
    if not s[k - 1] > s[0] * 1e-14:
        raise ValueError(f"sigma_{k} is numerically zero: choose a smaller order")
    if s[k - 1] - s[k] <= 1e-12 * s[0]:
        raise ValueError(
            f"sigma_{k} = sigma_{k + 1} (numerically): the truncation is not unique; "
            "choose another order"
        )
    root = s[:k] ** -0.5
    W = (Lo @ Uo[:, :k]) * root
    V = (Lc @ Zt[:k].T) * root
    reduced = LinearSystem(
        A=W.T @ A @ V,
        B=W.T @ B,
        C=C @ V,
        D=system.D,
        state_space=Box(np.full(k, -np.inf), np.full(k, np.inf)),
        input_space=system.input_space,
        output_space=system.output_space,
        time=system.time,
        name=(system.name + " " if system.name else "") + f"(balanced truncation, k={k})",
        input_names=system.input_names,
    )
    if not _stable(reduced.A, ct):
        raise ValueError("the reduced system is not stable (numerically); try another order")
    return BalancedTruncation(system, reduced, k, s, W, V, (P, Q, Lc, Lo, Uo, s, Zt))


# ----------------------------------------------------------------------------- bounds


def _box(S, n: int, name: str, default=None) -> Box:
    if S is None:
        S = default
    if S is None:
        raise ValueError(f"give the box {name}")
    if isinstance(S, Box):
        B = S
    else:
        lo, hi = S
        B = Box(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
    if B.lo.shape != (n,):
        raise ValueError(f"{name} must have dimension {n}")
    if not (np.all(np.isfinite(B.lo)) and np.all(np.isfinite(B.hi))):
        raise ValueError(f"{name} must be bounded")
    return B


def _boxes(bt, X0, U):
    n, m = bt.concrete.n_x, bt.concrete.n_u
    init = bt.concrete.initial
    if init is None or init is bt.concrete.state_space:
        init = Box(np.zeros(n), np.zeros(n))  # no initial set declared (default X = initial)
    elif X0 is None and not isinstance(init, Box):
        raise ValueError("the system's initial set is not a box: give the box X0")
    X0 = _box(X0, n, "X0", default=init)
    inp = bt.concrete.input_space
    U = _box(U, m, "U", default=inp if isinstance(inp, Box) else None)
    return X0, U


def _decay(A):
    """(P factor L, rate rho) with ||A x||_P <= rho ||x||_P, ||x||_P = ||L^T x||, rho < 1
    (discrete time), from A^T P A - P = -I; rho is the largest generalised eigenvalue."""
    P = la.solve_discrete_lyapunov(A.T, np.eye(A.shape[0]))
    P = (P + P.T) / 2
    L = la.cholesky(P, lower=True)
    rho2 = la.eigh(A.T @ P @ A, P, eigvals_only=True)[-1]
    rho = float(np.sqrt(max(rho2, 0.0)))
    if not rho < 1:
        raise ValueError("no decay rate found (system not stable numerically)")
    return L, rho


def peak_error_bound(
    bt: BalancedTruncation, X0=None, U=None, *, method: str = "auto", rtol: float = 1e-9,
    max_steps: int = 1_000_000, constant: str = "lam1992",
) -> PeakErrorBound:  # fmt: skip
    """A bound :math:`\\varepsilon` with :math:`|y_i(t) - y_{r,i}(t)| \\le \\varepsilon_i` for every
    time, every input with values in the box ``U`` (shared by both systems) and every initial
    state :math:`x(0) \\in X_0` with :math:`x_r(0) = W^\\top x(0)`.

    ``X0`` defaults to the system's declared initial set (a bounded box), or
    :math:`\\{0\\}` when it declares none (initial set = state space); ``U`` to the
    system's input space (a box).
    ``method``:

    - ``"exact_sum"`` (discrete time; the default there): with the error system
      :math:`(\\bar A, \\bar B, \\bar C)` (:meth:`BalancedTruncation.error_system`),
      :math:`\\phi_i(t) = \\bar C_i \\bar A^t`, :math:`M = (I; W^\\top)`, :math:`u = c + v`
      (:math:`c` the centre of ``U``, :math:`|v_j| \\le r_j`, :math:`x_0 = c_x + \\xi`,
      :math:`|\\xi_l| \\le r_{x,l}`), linearity gives

      .. math::

         y_i(t) - y_{r,i}(t) = \\phi_i(t) (M x_0 - (I - \\bar A)^{-1} \\bar B c)
         + \\bar C_i (I - \\bar A)^{-1} \\bar B c + \\sum_{s < t} \\phi_i(t - 1 - s) \\bar B v_s,

      so :math:`\\varepsilon_i = \\sup_t (|\\phi_i(t) z_c + d_i| + |\\phi_i(t) M| r_x) + \\sum_j
      r_j \\sum_{t \\ge 0} |\\phi_i(t) \\bar B_j|` bounds it (triangle inequality; the sup over
      the boxes is attained for each :math:`t` separately) [elementary]. The sums run exactly
      up to a step :math:`K`; for :math:`t \\ge K`, :math:`|\\phi_i(t) y| \\le \\|\\phi_i(K)\\|_*
      \\rho^{t-K} \\|y\\|_P` with a Lyapunov matrix :math:`P` of each diagonal block
      (:math:`\\bar A^\\top P \\bar A \\preceq \\rho^2 P`), which bounds the rest [elementary].
      :math:`K` grows until the rest is below ``rtol`` times the bound (it is always added,
      so ``rtol`` only affects tightness).
    - ``"tran2017"`` (continuous time; the default there): [tran2017order]
      :math:`\\varepsilon_i = e_{1,i} + e_2` with Thm. 3, :math:`e_2 = 2 \\sum_{j > k} (4j - 3)
      \\sigma_j \\|u\\|_\\infty` by default (the :math:`L_1` constant of [lam1992l1];
      ``constant="tran2017"`` gives Tran's printed :math:`2j - 1`), and Thm. 1 corrected
      (square root, see :func:`tran2017_bound`).
      Here :math:`\\|u\\|_\\infty` is the largest Euclidean norm of a point of ``U``
      (conservative: Tran et al. do not say which vector norm).
    """
    if method == "auto":
        method = "tran2017" if bt.continuous else "exact_sum"
    if method == "tran2017":
        return tran2017_bound(bt, X0, U, constant=constant)
    if method != "exact_sum":
        raise ValueError("method must be 'auto', 'exact_sum' or 'tran2017'")
    if bt.continuous:
        raise ValueError(
            "exact_sum is for discrete time; for a continuous-time system use 'tran2017' or "
            "discretise it first (python-control sample_system, then LinearSystem.from_control)"
        )
    X0, U = _boxes(bt, X0, U)
    c, r = bt.concrete, bt.reduced
    A, Ar = c.A, r.A
    n, k = A.shape[0], Ar.shape[0]
    Ab, Bb, Cb = bt.error_system()
    cx, rx = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    cu, ru = (U.lo + U.hi) / 2, (U.hi - U.lo) / 2
    # constant-input steady part: (I - Ab)^{-1} Bb c
    zc_input = np.concatenate(
        [la.solve(np.eye(n) - A, c.B @ cu), la.solve(np.eye(k) - Ar, r.B @ cu)]
    )
    d = Cb @ zc_input  # error of the steady states
    zc = np.concatenate([cx, bt.W.T @ cx]) - zc_input
    # Lyapunov decay of each block
    L1, rho1 = _decay(A)
    L2, rho2 = _decay(Ar)
    rho = max(rho1, rho2)

    def pnorm(z):  # ||z||_P, z of length n + k (rows: columns of a matrix)
        return np.hypot(np.linalg.norm(L1.T @ z[:n], axis=0), np.linalg.norm(L2.T @ z[n:], axis=0))

    def dual(phi):  # ||phi_i||_* per row
        a = la.solve_triangular(L1, phi[:, :n].T, lower=True)
        b = la.solve_triangular(L2, phi[:, n:].T, lower=True)
        return np.hypot(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))

    # sup over the box of ||M xi||_P <= sum_l r_l ||M e_l||_P (only coordinates with r_l > 0)
    idx = np.flatnonzero(rx > 0)
    Mcols = np.vstack([np.eye(n)[:, idx], bt.W.T[:, idx]]) if idx.size else np.zeros((n + k, 0))
    R_init = float(pnorm(zc[:, None])[0]) + float(np.sum(rx[idx] * pnorm(Mcols)))
    nB = pnorm(Bb)  # ||Bb_j||_P

    phi1, phi2 = c.C.astype(float).copy(), -r.C.astype(float).copy()
    p = phi1.shape[0]
    sup_init = np.zeros(p)
    S = np.zeros((p, Bb.shape[1]))
    steps = 0
    WT, B1, B2 = bt.W.T, c.B, r.B
    tiny = np.finfo(float).tiny
    # block length: up to 512 steps, and at most ~2e6 numbers per (steps x outputs x states
    # or inputs)
    # array, so systems with many outputs and states keep the memory of a few steps
    max_block = int(max(1, min(512, 2_000_000 // max(1, p * max(n + k, Bb.shape[1])))))
    block = min(16, max_block)
    # The steps t = steps, ..., steps + nb - 1 are handled together: phi(t) is propagated
    # step by step (as before), and the sums, maxima and the stopping test of every step of
    # the block are evaluated at once; the first step that passes the test ends the loop,
    # with exactly the values a step-by-step loop would have had there (up to rounding).
    while True:
        nb = max(1, min(block, max_steps - steps))
        P1 = np.empty((nb + 1, p, n))
        P2 = np.empty((nb + 1, p, k))
        P1[0], P2[0] = phi1, phi2
        for j in range(nb):
            P1[j + 1] = P1[j] @ A
            P2[j + 1] = P2[j] @ Ar
        c1, c2 = P1[:nb], P2[:nb]  # phi(t)
        phiM = c1 + c2 @ WT  # phi M with M = (I; W^T)
        val = np.abs(c1 @ zc[:n] + c2 @ zc[n:] + d) + np.abs(phiM) @ rx  # (nb, p)
        sups = np.maximum.accumulate(np.concatenate([sup_init[None], val]), axis=0)[1:]
        inc = np.abs(c1 @ B1 + c2 @ B2)  # (nb, p, m)
        Ss = np.cumsum(np.concatenate([S[None], inc]), axis=0)[1:]
        nxt = np.concatenate([P1[1:], P2[1:]], axis=2).reshape(nb * p, n + k)
        q = dual(nxt).reshape(nb, p)  # ||phi_i(t + 1)||_*
        tail_init = np.abs(d) + q * R_init
        tail_sum = q[:, :, None] * nB / (1.0 - rho)
        init_part = np.maximum(sups, tail_init)
        input_part = (Ss + tail_sum) @ ru
        eps_all = init_part + input_part
        slack_all = (init_part - sups) + tail_sum @ ru
        done = np.all(slack_all <= rtol * np.maximum(eps_all, tiny), axis=1)
        done[-1] |= steps + nb >= max_steps
        if done.any():
            j = int(np.argmax(done))
            steps += j + 1
            eps, init_part, input_part = eps_all[j], init_part[j], input_part[j]
            slack = slack_all[j]
            break
        steps += nb
        sup_init, S = sups[-1], Ss[-1]
        phi1, phi2 = P1[nb], P2[nb]
        block = min(2 * block, max_block)
    note = (
        "ddma's exact-sum peak bound (exact impulse-response sums up to step K, Lyapunov "
        "tail; elementary, see docs/methods/tran2017order.md)"
    )
    return PeakErrorBound(
        epsilon=eps,
        initial_part=init_part,
        input_part=input_part,
        method="exact_sum",
        X0=X0,
        U=U,
        steps=steps,
        tail=slack,
        sources=(),
        results=(),
        note=note,
        truncation=bt,
    )


def error_range(bt: BalancedTruncation, X0=None, U=None, *, steps: int):
    """Exact range of the output error :math:`y(t) - y_r(t)` at each step
    :math:`t = 0, \\dots,` ``steps`` of a discrete-time truncation, over every initial state
    :math:`x(0) \\in X_0` (with :math:`x_r(0) = W^\\top x(0)`) and every input sequence with
    values in ``U`` shared by both systems.

    The error is the output of the error system :math:`(\\bar A, \\bar B, \\bar C)`
    (:meth:`BalancedTruncation.error_system`) from :math:`z_0 = (x_0; W^\\top x_0)`, so its
    range is :func:`ddma.methods.reachability.linear_output_range` of that system with the initial
    set :math:`(I; W^\\top) X_0` ([leguernic2010reachability], Props. 1-2). Returns
    ``(lo, hi)``, each ``(steps + 1, p)``, both attained. Unlike
    :func:`peak_error_bound` it holds only up to ``steps`` (no tail), and is per step, so it
    is tighter on a finite horizon; it costs ``steps`` products with the
    :math:`(n + k)`-state error system. ``X0`` and ``U`` default as in
    :func:`peak_error_bound`.
    """
    from .reachability import linear_output_range

    if bt.continuous:
        raise ValueError("error_range is for discrete time; discretise the system first")
    X0, U = _boxes(bt, X0, U)
    Ab, Bb, Cb = bt.error_system()
    n = bt.concrete.A.shape[0]
    M = np.vstack([np.eye(n), bt.W.T])
    return linear_output_range(Ab, Bb, Cb, X0, U, int(steps), T=M)


def tran2017_bound(
    bt: BalancedTruncation, X0=None, U=None, *, constant: str = "lam1992"
) -> PeakErrorBound:
    """The a priori bound of [tran2017order] for a continuous-time balanced truncation:
    :math:`\\varepsilon_i = e_{1,i} + e_2` with

    - Thm. 3: :math:`e_2 = \\|g - g_r\\|_1 \\, \\|u\\|_\\infty`, with
      :math:`\\|u\\|_\\infty` the largest Euclidean norm of a point of ``U`` and an
      impulse-response (:math:`L_1`) bound chosen by ``constant``:

      - ``"lam1992"`` (default): :math:`\\|g - g_r\\|_1 \\le 2 \\sum_{j=k+1}^{n} (4j - 3)
        \\sigma_j` [lam1992l1], Cor. 3.1 and Rem. 3.2 (Hankel singular values counted with
        multiplicity); the :math:`L_1` norm is of the largest singular value of the impulse
        response, so it bounds the Euclidean norm of the output error for inputs bounded in the
        Euclidean norm. Zero Hankel singular values (a non-minimal realization) add nothing:
        the truncation equals that of a minimal realization [elementary].
      - ``"tran2017"``: :math:`2 \\sum_{j=k+1}^{n} (2j - 1) \\sigma_j`, as printed in Thm. 3
        and used for Table 4; Tran et al. quote it from Obinata and Anderson (not read by ddma,
        and smaller than [lam1992l1]), recorded as the uncertified assumption
        ``l1_impulse_bound``;
    - Thm. 1, **corrected**: :math:`e_{1,i} = \\|\\bar C_i\\| \\sup_{x_0 \\in X_0}
      \\|\\bar x_0\\|`, :math:`\\bar x_0 = (H x_0, S H x_0)`, :math:`\\bar C = (C H^{-1}, -C_r)`.
      The printed statement has :math:`\\lambda_{max}(\\bar C_i^\\top \\bar C_i) =
      \\|\\bar C_i\\|^2` in place of :math:`\\|\\bar C_i\\|`; its proof bounds the square of
      the error by that product, and Table 4 uses the square root (literature errata). The
      proof uses that the balanced realization is contractive in the Euclidean norm
      (:math:`\\tilde A + \\tilde A^\\top \\preceq 0`); ddma checks this numerically. The
      supremum of :math:`\\|\\bar x_0\\|` is bounded componentwise, as in Sec. 3.4.

    With :math:`X_0 = \\{0\\}` (the default) :math:`e_1 = 0` and no full balancing is needed;
    otherwise the Gramians must be nonsingular (numerically), since :math:`H` is the full
    balancing transformation.
    """
    if not bt.continuous:
        raise ValueError("tran2017 is the continuous-time bound; use 'exact_sum'")
    X0, U = _boxes(bt, X0, U)
    n, k = bt.concrete.n_x, bt.order
    s = bt.hsv
    j = np.arange(k + 1, n + 1)
    unorm = float(np.linalg.norm(np.maximum(np.abs(U.lo), np.abs(U.hi))))
    if constant == "lam1992":
        weights = 4 * j - 3
    elif constant == "tran2017":
        weights = 2 * j - 1
    else:
        raise ValueError("constant must be 'lam1992' or 'tran2017'")
    e2 = 2.0 * float(np.sum(weights * s[k:])) * unorm
    p = bt.concrete.C.shape[0]
    if np.all(X0.lo == 0) and np.all(X0.hi == 0):
        e1 = np.zeros(p)
    else:
        e1 = _tran_thm1(bt, X0)
    note = (
        "Tran et al. 2017 Thm. 3 (input part) and Thm. 1 with the square root its proof "
        "gives (the printed statement lacks it; literature errata); L1 constant: "
        + ("Lam and Anderson 1992, Cor. 3.1" if constant == "lam1992" else "Tran Thm. 3")
    )
    sources = (Citation(TRAN, "Thm. 1 (corrected: square root), Thm. 3, eq. (4)"),)
    assumptions = ()
    if constant == "lam1992":
        sources += (Citation(LAM, "Cor. 3.1, Rem. 3.2"),)
    else:
        assumptions = (
            Assumption(
                "l1_impulse_bound",
                "the impulse-response bound ||g - g_r||_1 <= 2 sum_{j>k} (2j - 1) sigma_j "
                "behind Thm. 3, quoted by Tran et al. from Obinata and Anderson; not read by "
                "ddma (Lam and Anderson 1992 prove only the larger 2 sum (4j - 3) sigma_j)",
                certified=False,
                source=Citation(TRAN, "Thm. 3 and its proof"),
            ),
        )
    return PeakErrorBound(
        epsilon=e1 + e2,
        initial_part=e1,
        input_part=np.full(p, e2),
        method="tran2017",
        X0=X0,
        U=U,
        truncation=bt,
        sources=sources,
        note=note,
        assumptions=assumptions,
    )


def _tran_thm1(bt: BalancedTruncation, X0: Box) -> np.ndarray:
    _P, _Q, Lc, Lo, Uo, s, Zt = bt._full
    k = bt.order
    if not s[-1] > s[0] * 1e-12:
        raise ValueError(
            "the Gramians are numerically singular: Tran et al. Thm. 1 needs the full "
            "balancing transformation; use X0 = {0} or a discrete-time model with 'exact_sum'"
        )
    root = s**-0.5
    H = ((Lo @ Uo) * root).T  # x_tilde = H x
    Hinv = (Lc @ Zt.T) * root
    At = H @ bt.concrete.A @ Hinv
    mu = la.eigvalsh(At + At.T)[-1]
    # tolerance: rounding level of the balanced matrix (recorded in 'floating_point')
    if mu > 1e-8 * max(1.0, np.abs(At).max()):
        raise ValueError(
            "the balanced realization is not contractive numerically (A~ + A~^T has a "
            f"positive eigenvalue {mu:.3g}); Tran et al. Thm. 1 does not apply"
        )
    M = np.vstack([H, H[:k]])
    cx, rx = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    sup = np.abs(M @ cx) + np.abs(M) @ rx  # componentwise bound of |x_bar_0|
    Cb = np.hstack([bt.concrete.C @ Hinv, -bt.reduced.C])
    return np.linalg.norm(Cb, axis=1) * float(np.linalg.norm(sup))
