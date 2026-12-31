"""Finite abstractions of networks, built part by part with a small-gain condition (Swikir and
Zamani 2019).

A network has :math:`N` subsystems :math:`x_i^+ = f_i(x_i, u_i, w_i)`, :math:`y_i = h_i(x_i)`,
whose internal inputs :math:`w_i` are outputs of the other subsystems. Each subsystem gets its own
abstraction and an **alternating simulation function** in max form (`swikir2019compositional`,
Def. 1.2; :class:`AlternatingFunction`):

.. math::

   \\alpha_i(\\|h_i(x_i) - \\hat h_i(\\hat x_i)\\|) \\le V_i(x_i, \\hat x_i), \\qquad
   V_i(x_i^+, \\hat x_i^+) \\le \\max\\{\\sigma_i(V_i), \\rho_i(\\|w_i - \\hat w_i\\|),
   \\rho^{ext}_i(\\|\\hat u_i\\|), \\varepsilon_i\\}.

With the gains :math:`\\gamma_{ii} = \\sigma_i`, :math:`\\gamma_{ij} = \\rho_i \\circ
\\alpha_j^{-1}` for a neighbour :math:`j`, the **small-gain condition** (2.7) asks that every cycle
of gains is below the identity. Then there are :math:`\\delta_i` with :math:`\\delta_i^{-1} \\circ
\\gamma_{ij} \\circ \\delta_j < \\mathrm{id}`, and :math:`V = \\max_i \\delta_i^{-1}(V_i)` is an
alternating simulation function between the networks (Thm. 2.4; :func:`compose`). The error of the
whole network is a maximum over the parts, not a sum.

Gains here are powers :math:`c\\,s^p` (:class:`PowerGain`), a class closed under composition and
inversion; the source allows any function of class :math:`\\mathcal K_\\infty`. The scaling
:math:`\\delta` is the smallest one (:func:`small_gain`) [elementary].

Subsystems with derivative bounds have functions in **sum form**, :math:`V_i^+ \\le \\sum_j
\\Gamma_{ij} V_j + o_i`. :func:`max_form` gives the max form (proof of Thm. 3.3), and
:func:`sum_form_error` the bound :math:`(I - \\Gamma)^{-1} o`, which needs only that the spectral
radius of :math:`\\Gamma` is below 1 [elementary].

:func:`network_safety` uses this: one grid per part, one safety game per part that assumes the
other parts safe, and one controller for the network.

The gain printed for the source's rooms is too small, the feedback of its second example does not
contract, and Remark 3.7 has a wrong sign of an exponent; see the theory page R-0157.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    BallWitness,
    Box,
    Citation,
    Coupling,
    Decrease,
    DiscreteTime,
    Distance,
    FiniteSet,
    FiniteTransitionSystem,
    Guarantee,
    IndexBoxTransitions,
    InputPoints,
    LinearCoupling,
    LinearSystem,
    Method,
    Network,
    OnDemandTransitions,
    PointDynamics,
    PointOutput,
    Precision,
    Relation,
    RelationHolds,
    ScaledOutput,
    SpecificationSatisfied,
    has,
    with_output,
)
from ..numerics.certificates import TOL, CertificateError

__all__ = [
    "SZ19",
    "PowerGain",
    "AlternatingFunction",
    "max_form",
    "linear_function",
    "stabilizing_feedback",
    "SmallGain",
    "small_gain",
    "worst_cycle",
    "NetworkFunction",
    "compose",
    "sum_form_error",
    "network_parts",
    "PointFeedback",
    "Part",
    "network_error",
    "NetworkSafetyController",
    "network_safety",
]

SZ19 = "swikir2019compositional"
#: default decay kept by the scaling: delta_i^-1 o gamma_ij o delta_j <= RATE * id
RATE = 1 - 1e-6


@dataclass(frozen=True)
class PowerGain:
    """The function :math:`s \\mapsto c\\,s^p` on :math:`s \\ge 0`, with :math:`c \\ge 0`,
    :math:`p > 0` (``coeff``, ``power``); :math:`c = 0` is the zero function."""

    coeff: float
    power: float = 1.0

    def __post_init__(self):
        if not (np.isfinite(self.coeff) and self.coeff >= 0):
            raise ValueError("the coefficient must be finite and at least 0")
        if not (np.isfinite(self.power) and self.power > 0):
            raise ValueError("the power must be finite and positive")

    def __call__(self, s):
        return self.coeff * np.asarray(s, float) ** self.power

    def after(self, inner: PowerGain) -> PowerGain:
        """:math:`\\text{self} \\circ \\text{inner}`."""
        return PowerGain(self.coeff * inner.coeff**self.power, self.power * inner.power)

    def inverse(self) -> PowerGain:
        """The inverse function (needs :math:`c > 0`)."""
        if self.coeff == 0:
            raise ValueError("the zero function has no inverse")
        return PowerGain(self.coeff ** (-1 / self.power), 1 / self.power)


def _gain(g) -> PowerGain:
    return g if isinstance(g, PowerGain) else PowerGain(float(g))


@dataclass(frozen=True)
class AlternatingFunction:
    """The constants of an alternating simulation function in max form
    (`swikir2019compositional`, Def. 1.2, (1.2)-(1.3)): ``alpha``, ``sigma``, ``rho_int`` and
    ``rho_ext`` are gains (a number ``c`` stands for :math:`s \\mapsto cs`), ``eps`` is
    :math:`\\varepsilon \\ge 0`. ``sigma`` must be linear and below the identity. The record holds
    constants only: that they fit a given pair of systems is the caller's claim."""

    alpha: PowerGain
    sigma: PowerGain
    rho_int: PowerGain
    eps: float
    rho_ext: PowerGain = PowerGain(0.0)
    name: str = ""

    def __post_init__(self):
        for k in ("alpha", "sigma", "rho_int", "rho_ext"):
            object.__setattr__(self, k, _gain(getattr(self, k)))
        if self.alpha.coeff == 0:
            raise ValueError("alpha must be of class K-infinity, not zero")
        if self.sigma.power != 1 or not self.sigma.coeff < 1:
            raise ValueError("sigma must be s -> c s with c < 1 (Def. 1.2)")
        if not (np.isfinite(self.eps) and self.eps >= 0):
            raise ValueError("eps must be finite and at least 0")


def max_form(kappa, gamma_int, offset, *, lam=1.0, psi=0.99, alpha=1.0, name=""):
    """The max form of :math:`V^+ \\le (1 - \\kappa)V + \\gamma(\\|w - \\hat w\\|) + o`
    (`swikir2019compositional`, proof of Thm. 3.3 and Remark 3.4, for linear :math:`\\kappa`,
    :math:`\\psi`, :math:`\\lambda`):

    .. math::

       \\sigma = 1 - \\kappa(1 - \\psi), \\quad \\rho = \\frac{1 + \\lambda}{\\kappa\\psi}\\gamma,
       \\quad \\varepsilon = \\frac{1 + 1/\\lambda}{\\kappa\\psi} o .

    ``kappa`` in (0, 1], ``psi`` in (0, 1), ``lam`` > 0. The source uses :math:`\\lambda = 1`,
    :math:`\\psi = 0.99`."""
    if not 0 < kappa <= 1:
        raise ValueError("kappa must lie in (0, 1]")
    if not (0 < psi < 1 and lam > 0):
        raise ValueError("needs 0 < psi < 1 and lam > 0")
    g = _gain(gamma_int)
    return AlternatingFunction(
        alpha=alpha,
        sigma=1 - kappa * (1 - psi),
        rho_int=PowerGain((1 + lam) / (kappa * psi) * g.coeff, g.power),
        eps=(1 + 1 / lam) / (kappa * psi) * float(offset),
        name=name,
    )


def linear_function(
    A, B, C, D, K, Z, *, kappa_c, theta, eta, mu=0.0, psi=0.99, lam=1.0, name=""
) -> AlternatingFunction:
    """The alternating simulation function :math:`V = \\sqrt{(x - \\hat x)^\\top Z (x - \\hat x)}`
    of a linear subsystem :math:`x^+ = Ax + Bu + Dw`, :math:`y = Cx`, and its grid abstraction,
    with the interface :math:`u = K(x - \\hat x) + \\hat u` (`swikir2019compositional`, Thm. 3.8).

    ``eta`` bounds the rounding of the abstract state in the maximum norm. ``mu`` bounds
    :math:`\\|u - K(x - \\hat x) - \\hat u\\|` when the concrete input is rounded too. Checked:
    :math:`Z \\succ 0`, :math:`0 < \\kappa_c < 1`, :math:`\\theta > 0` and :math:`(1 + 2\\theta)(A +
    BK)^\\top Z (A + BK) \\preceq \\kappa_c Z` (3.6); raises
    :class:`~ddma.numerics.certificates.CertificateError` otherwise. :math:`\\alpha(s) =
    \\sqrt{\\lambda_{min}(Z)/\\lambda_{max}(C^\\top C)}\\, s`, without the factor :math:`1/n` under
    the root of the source, which is not needed [elementary]."""
    A, B, C, D, K, Z = (np.atleast_2d(np.asarray(M, float)) for M in (A, B, C, D, K, Z))
    n = A.shape[0]
    if not (0 < kappa_c < 1 and theta > 0):
        raise ValueError("needs 0 < kappa_c < 1 and theta > 0 (Assumption 3.6)")
    if not np.allclose(Z, Z.T, rtol=0, atol=1e-12 * np.abs(Z).max()):
        raise ValueError("Z must be symmetric")
    z = np.linalg.eigvalsh(Z)
    if z[0] <= TOL * max(1.0, z[-1]):
        raise CertificateError("Z must be positive definite (Assumption 3.6)")
    top = _contraction_excess(A + B @ K, Z, kappa_c, theta)
    if top > TOL:
        raise CertificateError(f"(3.6) fails: relative violation {top:.3g}")
    root = np.linalg.cholesky(Z).T  # ||root x||_2 = sqrt(x' Z x)
    drive = np.sqrt(D.shape[1] * (1 + theta + theta**2) / theta) * np.linalg.norm(root @ D, 2)
    rounding = np.sqrt(n * (2 + theta) * z[-1] / theta)
    offset = rounding * (float(eta) + np.linalg.norm(B, np.inf) * float(mu))
    return max_form(
        1 - np.sqrt(kappa_c), drive, offset, lam=lam, psi=psi,
        alpha=np.sqrt(z[0]) / np.linalg.norm(C, 2), name=name,
    )  # fmt: skip


def _contraction_excess(E, Z, kappa_c, theta):
    """How much (3.6) is violated by the closed loop ``E``: the largest eigenvalue of
    :math:`(1 + 2\\theta) E^\\top Z E - \\kappa_c Z` over the one of :math:`Z`."""
    S = (1 + 2 * theta) * E.T @ Z @ E - kappa_c * Z
    return float(np.linalg.eigvalsh((S + S.T) / 2)[-1] / np.linalg.eigvalsh(Z)[-1])


def stabilizing_feedback(A, B, *, kappa_c=0.5, theta=0.1):
    """``(K, Z)`` with (3.6) of `swikir2019compositional` from the linear matrix inequality

    .. math::

       \\begin{bmatrix} \\kappa_c Q & (AQ + BM)^\\top \\ AQ + BM & Q/(1 + 2\\theta)
       \\end{bmatrix} \\succeq 0, \\qquad Z = Q^{-1},\\ K = M Z .

    The source prints :math:`(1 + 2\\theta)Q` for :math:`Q/(1 + 2\\theta)` (Remark 3.7), which
    does not give (3.6) (R-0157). Needs cvxpy; raises
    :class:`~ddma.numerics.certificates.CertificateError` when no solution is found."""
    import cvxpy as cp

    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    n, m = B.shape
    Q, M = cp.Variable((n, n), symmetric=True), cp.Variable((m, n))
    E = A @ Q + B @ M
    # a little stricter than asked, because the solver returns a point on the border
    kappa = kappa_c * (1 - 1e-5)
    block = cp.bmat([[kappa * Q, E.T], [E, Q / (1 + 2 * theta)]])
    t = cp.Variable()
    problem = cp.Problem(
        cp.Minimize(t), [(block + block.T) / 2 >> 0, Q >> np.eye(n), Q << t * np.eye(n)]
    )
    try:
        problem.solve(solver="CLARABEL")
    except cp.error.SolverError as e:
        raise CertificateError(f"the solver failed: {e}") from e
    if Q.value is None:
        raise CertificateError("no feedback found for this kappa_c and theta")
    Z = np.linalg.inv((Q.value + Q.value.T) / 2)
    K, Z = M.value @ Z, (Z + Z.T) / 2
    if _contraction_excess(A + B @ K, Z, kappa_c, theta) > TOL:
        raise CertificateError("the solver's feedback does not satisfy (3.6)")
    return K, Z


# ------------------------------------------------------------------------------ small gain


def _exponents(P, C):
    """:math:`q > 0` with :math:`q_i = p_{ij} q_j` on every edge, or ``None`` if there is none."""
    n = len(P)
    q = np.zeros(n)
    for s in range(n):
        if q[s]:
            continue
        q[s], stack = 1.0, [s]
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(C[i]):  # edge j -> i
                if not q[j]:
                    q[j] = q[i] / P[i, j]
                    stack.append(j)
            for k in np.flatnonzero(C[:, i]):
                if not q[k]:
                    q[k] = q[i] * P[k, i]
                    stack.append(k)
    i, j = np.nonzero(C)
    if np.any(np.abs(q[i] - P[i, j] * q[j]) > 1e-12 * q[i]):
        return None
    return q


def _matrices(gains):
    n = len(gains)
    C, P = np.zeros((n, n)), np.ones((n, n))
    for i, row in enumerate(gains):
        if len(row) != n:
            raise ValueError("gains must be a square table")
        for j, g in enumerate(row):
            if g is not None:
                g = _gain(g)
                C[i, j], P[i, j] = g.coeff, g.power
    return C, P


def _normalized(gains):
    """``(L, q)``: linear gains ``L`` equivalent to the table under :math:`\\delta_i(s) =
    (d_i s)^{q_i}`."""
    if isinstance(gains, np.ndarray):
        L = np.asarray(gains, float)
        if L.ndim != 2 or L.shape[0] != L.shape[1] or np.any(L < 0) or not np.all(np.isfinite(L)):
            raise ValueError("a gain matrix must be square, finite and nonnegative")
        return L, np.ones(len(L))
    C, P = _matrices(gains)
    q = _exponents(P, C)
    if q is None:
        raise ValueError(
            "the powers of the gains do not fit together: a cycle whose powers do not multiply "
            "to 1 is never below the identity at every s, and gains without such a cycle but "
            "with two paths of different powers are not covered"
        )
    return np.where(C > 0, C ** (1 / q[:, None]), 0.0), q


def worst_cycle(gains) -> float:
    """The largest geometric mean of the gains along a cycle (Karp's formula, :math:`O(N^3)`).
    The small-gain condition (2.7) of `swikir2019compositional` holds iff it is below 1. ``gains``
    is a matrix of linear gains or a table of :class:`PowerGain` (``None``: no gain)."""
    L, _ = _normalized(gains)
    n = len(L)
    with np.errstate(divide="ignore"):
        W = np.log(L)
    best = -np.inf
    D = np.empty((n + 1, n))
    D[0] = 0.0  # a source joined to every node by an edge of weight 0
    for k in range(n):
        D[k + 1] = np.max(W + D[k][None, :], axis=1)
    last = D[n]
    ok = np.isfinite(last)
    if ok.any():
        steps = n - np.arange(n)[:, None]
        with np.errstate(invalid="ignore"):
            means = (last[None, :] - D[:n]) / steps
        means = np.where(np.isfinite(D[:n]), means, np.inf)
        best = means.min(axis=0)[ok].max()
    return float(np.exp(best))


@dataclass(frozen=True, eq=False)
class SmallGain:
    """A scaling that proves the small-gain condition: ``delta[i]`` is :math:`\\delta_i`,
    ``rate`` a number below 1 with :math:`\\delta_i^{-1} \\circ \\gamma_{ij} \\circ \\delta_j
    \\le \\text{rate} \\cdot \\mathrm{id}` for all :math:`i, j` (condition (2.8) of
    `swikir2019compositional`)."""

    delta: tuple
    rate: float


def small_gain(gains, offsets=None, *, rate=RATE) -> SmallGain:
    """The scaling :math:`\\delta` of `swikir2019compositional`, (2.8), for a table of gains
    :math:`\\gamma_{ij}` (a nonnegative matrix of linear gains, or rows of :class:`PowerGain`
    and ``None``).

    For linear gains it is the smallest solution of :math:`\\delta_i \\ge \\phi_i` (``offsets``)
    and :math:`\\text{rate} \\cdot \\delta_i \\ge \\gamma_{ij}\\delta_j`, found by iteration:
    :math:`\\delta_i` is the largest value of a path of gains divided by ``rate`` that ends in
    :math:`i`. So the bound :math:`V_i \\le \\delta_i` is the smallest that (2.8) with this rate can
    give [elementary]. Raises :class:`~ddma.numerics.certificates.CertificateError` when the
    iteration grows after :math:`N` rounds, which happens iff some cycle exceeds ``rate``."""
    L, q = _normalized(gains)
    n = len(L)
    if not 0 < rate < 1:
        raise ValueError("rate must lie in (0, 1)")
    phi = np.zeros(n) if offsets is None else np.asarray(offsets, float).reshape(n)
    if np.any(phi < 0) or not np.all(np.isfinite(phi)):
        raise ValueError("offsets must be finite and nonnegative")
    base = phi ** (1 / q)
    top = base.max() if base.max() > 0 else 1.0
    d = base = np.maximum(base, 1e-9 * top)
    G = L / rate
    for _ in range(n + 1):
        new = np.maximum(base, np.max(G * d[None, :], axis=1))
        if np.all(new <= d * (1 + 1e-14)):
            break
        d = new
    else:
        raise CertificateError(
            "the small-gain condition (2.7) fails: a cycle of gains is not below the identity"
        )
    # checked again from the numbers that are returned
    reached = float(np.max(L * d[None, :] / d[:, None], initial=0.0))
    if not reached < 1:
        raise CertificateError("the small-gain condition (2.7) fails after rounding")
    return SmallGain(tuple(PowerGain(d[i] ** q[i], q[i]) for i in range(n)), reached)


@dataclass(frozen=True, eq=False)
class NetworkFunction:
    """:math:`\\tilde V = \\max_i \\delta_i^{-1}(V_i)`, the alternating simulation function of the
    network (`swikir2019compositional`, Thm. 2.4; made by :func:`compose`).

    ``functions``: the parts; ``delta``: the scaling; ``rate``: :math:`\\tilde\\sigma`; ``eps``:
    :math:`\\tilde\\varepsilon`; ``offsets``: :math:`\\phi_i` (2.10)."""

    functions: tuple
    delta: tuple
    rate: float
    eps: float
    offsets: np.ndarray

    def decrease(self) -> Decrease:
        """The inequality :math:`\\tilde V^+ \\le \\max\\{\\tilde\\sigma \\tilde V, \\tilde
        \\varepsilon, \\tilde\\rho_{ext}(v)\\}` as the record shared by all certificate functions
        (:class:`ddma.core.Decrease`, R-0295); its offset is :meth:`level`."""

        def gain(v):
            return max(float(d.inverse()(f.rho_ext(v))) for f, d in zip(self.functions, self.delta))

        return Decrease(self.rate, self.eps, gain=gain, form="max")

    def level(self, input_bound=0.0) -> float:
        """:math:`\\max\\{\\tilde\\rho_{ext}(v), \\tilde\\varepsilon\\}` for abstract inputs with
        :math:`\\|\\hat u\\| \\le v`: once :math:`\\tilde V` is below it, it stays below."""
        ext = [d.inverse()(f.rho_ext(input_bound)) for f, d in zip(self.functions, self.delta)]
        return float(max([self.eps, *ext]))

    def part_errors(self, input_bound=0.0) -> np.ndarray:
        """Per part a bound of :math:`\\|h_i(x_i) - \\hat h_i(\\hat x_i)\\|` on the relation
        :math:`\\tilde V \\le` :meth:`level`."""
        v = self.level(input_bound)
        return np.array(
            [float(f.alpha.inverse()(d(v))) for f, d in zip(self.functions, self.delta)]
        )

    def precision(self, input_bound=0.0) -> float:
        """:math:`\\hat\\varepsilon` of Prop. 1.4, (1.7): the largest of :meth:`part_errors`."""
        return float(self.part_errors(input_bound).max())


def compose(functions, neighbours, *, rounding=0.0, lam=1.0, chi=2.0, scaling="smallest"):
    """The function of the network from those of its parts (`swikir2019compositional`, Thm. 2.4).

    ``neighbours[i]`` lists the parts whose outputs enter part ``i`` (or the
    :class:`~ddma.core.Network` itself, whose wiring says so). ``rounding``: bound of
    :math:`\\|\\hat w_{ij} - \\hat y_{ji}\\|` when a part reads rounded outputs of its neighbours
    (a number or one per part; :math:`\\hat\\varpi` in the source), split with ``lam``, and with
    ``chi`` (:math:`\\chi(s) = \\text{chi} \\cdot s`) when :math:`\\rho_i` is not linear (2.6),
    (2.10), Remark 2.5. ``scaling="identity"`` takes :math:`\\delta_i = \\mathrm{id}` as the source
    does in its examples, and needs every gain below the identity (Remark 2.7 (iii)); the default
    is the smallest scaling (:func:`small_gain`)."""
    functions = tuple(functions)
    n = len(functions)
    if isinstance(neighbours, Network):
        net = neighbours
        net.require_plain("the function of a network from those of its parts")
        if not net.own_inputs:
            raise ValueError("every part must receive its own inputs only")
        neighbours = net.neighbours
        if not isinstance(net.disturbance_coupling, LinearCoupling | Coupling):
            raise ValueError(
                "the disturbance coupling is a plain function, so a part may read itself: say what "
                "it reads with ddma.core.Coupling(function, reads)"
            )
    if len(neighbours) != n:
        raise ValueError("neighbours needs one list per part")
    r = np.broadcast_to(np.asarray(rounding, float), (n,))
    if np.any(r < 0) or not lam > 0 or not chi > 1:
        raise ValueError("needs rounding >= 0, lam > 0 and chi > 1")
    table, phi = [], np.zeros(n)
    for i, f in enumerate(functions):
        rho, rho_r = f.rho_int, f.rho_int
        grow = 1.0
        if r[i] > 0:
            grow = 1 + lam
            if rho.power != 1:
                rho = PowerGain(rho.coeff * chi**rho.power, rho.power)
                rho_r = PowerGain(f.rho_int.coeff * (chi / (chi - 1)) ** rho.power, rho.power)
        phi[i] = f.eps if r[i] == 0 else (1 + 1 / lam) * (float(rho_r(r[i])) + f.eps)
        row = [None] * n
        row[i] = f.sigma
        for j in neighbours[i]:
            if j == i:
                raise ValueError("a part is not its own neighbour")
            g = rho.after(functions[j].alpha.inverse())
            row[j] = PowerGain(grow * g.coeff, g.power)
        table.append(row)
    if all(g is None or g.power == 1 for row in table for g in row):
        table = _matrices(table)[0]
    if scaling == "identity":
        C, P = (table, np.ones((n, n))) if isinstance(table, np.ndarray) else _matrices(table)
        if np.any(P != 1) or C.max() >= 1:
            raise CertificateError(
                f"delta = id needs every gain below the identity (largest: {C.max():.4g})"
            )
        sg = SmallGain((PowerGain(1.0),) * n, float(C.max()))
    elif scaling == "smallest":
        sg = small_gain(table, phi)
    else:
        raise ValueError("scaling must be 'smallest' or 'identity'")
    eps = max(float(d.inverse()(p)) for d, p in zip(sg.delta, phi))
    return NetworkFunction(functions, sg.delta, sg.rate, eps, phi)


def sum_form_error(gains, offsets) -> np.ndarray:
    """:math:`e = (I - \\Gamma)^{-1} o`: if :math:`V_i^+ \\le \\sum_j \\Gamma_{ij} V_j + o_i` for
    all :math:`i` with a nonnegative :math:`\\Gamma` of spectral radius below 1, then the set
    :math:`\\{V_i \\le e_i\\}` is kept [elementary: :math:`\\Gamma e + o = e`]. Raises
    :class:`~ddma.numerics.certificates.CertificateError` when the radius is not below 1. The
    returned vector is checked and rounded up so that :math:`\\Gamma e + o \\le e` holds."""
    G, o = np.atleast_2d(np.asarray(gains, float)), np.asarray(offsets, float).reshape(-1)
    n = len(o)
    if G.shape != (n, n) or np.any(G < 0) or np.any(o < 0):
        raise ValueError("needs a nonnegative square matrix and nonnegative offsets")
    try:
        e, unit = np.linalg.solve(np.eye(n) - G, np.column_stack([o, np.ones(n)])).T
    except np.linalg.LinAlgError:
        unit = np.full(n, -1.0)
    # a positive vector v with G v < v exists iff the spectral radius is below 1
    if not (np.all(unit > 0) and np.all(G @ unit < unit)):
        raise CertificateError("the spectral radius of the gains is not below 1")
    e = np.maximum(e, 0.0) + 1e-9 * max(float(o.max()), 1e-300) * unit
    if not np.all(G @ e + o <= e):
        raise CertificateError("the error bound could not be confirmed after rounding")
    return e


# ------------------------------------------------------------------- safety, part by part


def network_parts(net, J_lo, J_hi) -> tuple:
    """``(states, inputs)`` per part of a :class:`~ddma.core.Network` in discrete time, for
    derivative bounds (n_x, n_x + n_u) of its step map in the state and input of the whole network.
    Refused when a bound that is not zero contradicts the wiring, or when a part depends on an
    input that another part decides."""
    if not isinstance(net, Network):
        raise TypeError("needs a ddma.core.Network (ddma.core.split_system takes a system apart)")
    if not (has(net.system, PointDynamics) and isinstance(net.system.time, DiscreteTime)):
        raise TypeError("needs a network in discrete time without random parts")
    net.require_plain("a model per part")
    if net.input_index is None:
        raise ValueError("the network does not say which part decides which input (input_index)")
    J = np.maximum(np.abs(np.asarray(J_lo, float)), np.abs(np.asarray(J_hi, float))) != 0
    known = net.system
    if isinstance(known, LinearSystem) and J.shape == (known.n_x, known.n_x + known.n_u):
        if np.any((np.hstack([known.A, known.B]) != 0) & ~J):
            raise ValueError("a derivative bound is zero where the linear network has an entry")
    n, m = net.system.n_x, net.system.n_u
    if J.shape != (n, n + m):
        raise ValueError(f"the derivative bounds must have shape {(n, n + m)}, got {J.shape}")
    for i, (s, c, near) in enumerate(zip(net.state_index, net.input_index, net.neighbours)):
        moved = J[s].any(axis=0)
        moved[np.concatenate([net.state_index[j] for j in {i, *near}])] = False
        moved[n + c] = False
        if moved.any():
            k = int(np.argmax(moved))
            what = f"state {k}" if k < n else f"input {k - n}"
            raise ValueError(
                f"part {net.names[i]!r} depends on {what} by the derivative bounds, but not by "
                "the network"
            )
    return tuple(
        (tuple(s.tolist()), tuple(c.tolist())) for s, c in zip(net.state_index, net.input_index)
    )


@dataclass(frozen=True, eq=False)
class PointFeedback(InputPoints):
    """Abstract input :math:`p` at abstract state :math:`q` is answered by :math:`u = u_p + K(x -
    \\hat x_q)` (the interface of `swikir2019compositional`, Def. 3.1): ``points`` lists the
    :math:`u_p`, ``centers`` the :math:`\\hat x_q`."""

    K: np.ndarray = None
    centers: np.ndarray = None
    name: str = field(default="point_feedback", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one-point set of :math:`u_p + K(x - \\hat x_q)`."""
        q = int(np.asarray(x_a).reshape(-1)[0])
        e = np.asarray(x_c, float).reshape(-1) - self.centers[q]
        return FiniteSet((self.points[int(u_a)] + self.K @ e)[None, :])


@dataclass(frozen=True, eq=False)
class Part:
    """One subsystem's grid and safety game: ``states``, ``inputs`` (columns in the network),
    ``axes`` (grid coordinates per state), ``points`` (all grid points), ``U`` (input points),
    ``transitions`` (:class:`~ddma.core.IndexBoxTransitions`), ``winning`` and ``allowed``."""

    states: tuple
    inputs: tuple
    axes: tuple
    points: np.ndarray
    U: np.ndarray
    transitions: IndexBoxTransitions
    winning: np.ndarray
    allowed: np.ndarray


@dataclass(frozen=True, eq=False)
class NetworkSafetyController:
    """A safety controller of a network, one independent controller per part
    (:func:`network_safety`).

    ``error`` (one number per state) is the radius of the relation: :math:`x` and a grid point
    :math:`\\hat x` are related iff :math:`|x_a - \\hat x_a| \\le e_a` for every state
    :math:`a`. The controlled set is the product over the parts of the points related to a winning
    grid point. Each part needs only its own state."""

    f: Callable
    parts: tuple
    error: np.ndarray
    step: np.ndarray
    gains: np.ndarray
    feedback: np.ndarray
    safe: Box
    U: object
    w_lo: np.ndarray
    w_hi: np.ndarray
    bound: str
    symmetric: bool
    origin: str
    certified: bool

    @property
    def n_x(self) -> int:
        """State dimension of the network."""
        return len(self.error)

    @property
    def n_u(self) -> int:
        """Input dimension of the network."""
        return self.feedback.shape[0]

    @property
    def empty(self) -> bool:
        """True when some part has no winning point (the controlled set is empty)."""
        return any(not p.winning.any() for p in self.parts)

    @property
    def n_grid_points(self) -> int:
        """Grid points of all parts together (the network's grid is their product)."""
        return sum(len(p.points) for p in self.parts)

    def _near(self, i, x):
        """(distance in units of the error, index) of the nearest winning point of part ``i``."""
        from scipy.spatial import cKDTree

        p = self.parts[i]
        key, cache = id(p.winning), self.__dict__.setdefault("_trees", {})
        s = list(p.states)
        if key not in cache:
            win = np.flatnonzero(p.winning)
            cache[key] = (cKDTree(p.points[win] / self.error[s]) if len(win) else None, win)
        tree, win = cache[key]
        if tree is None:
            return np.full(len(x), np.inf), np.zeros(len(x), int)
        dist, k = tree.query(x[:, s] / self.error[s], p=np.inf)
        return dist, win[k]

    def _choice(self, i):
        """Per grid point the middle one of its allowed inputs."""
        a = self.parts[i].allowed
        key, cache = id(a), self.__dict__.setdefault("_choices", {})
        if key not in cache:
            rank = np.cumsum(a, axis=1)
            cache[key] = np.argmax(rank >= (rank[:, -1:] + 1) // 2, axis=1)
        return cache[key]

    def contains(self, x) -> np.ndarray:
        """Which rows of ``x`` lie in the controlled set."""
        x = np.atleast_2d(np.asarray(x, float))
        return np.all([self._near(i, x)[0] <= 1 for i in range(len(self.parts))], axis=0)

    def control(self, x) -> np.ndarray:
        """The inputs at the rows of ``x``, all in the controlled set: per part :math:`\\hat u +
        K(x - \\hat x)` for the nearest winning grid point :math:`\\hat x` and the middle one of
        its allowed input points."""
        x = np.atleast_2d(np.asarray(x, float))
        u, xh = np.zeros((len(x), self.n_u)), np.zeros_like(x)
        for i, p in enumerate(self.parts):
            dist, k = self._near(i, x)
            if np.any(dist > 1):
                raise ValueError("a state lies outside the controlled set")
            xh[:, list(p.states)] = p.points[k]
            u[:, list(p.inputs)] = p.U[self._choice(i)[k]]
        return u + (x - xh) @ self.feedback.T

    def safe_input(self, x):
        """The input at one state, or ``None`` outside the controlled set."""
        x = np.asarray(x, float).reshape(1, -1)
        return self.control(x)[0] if self.contains(x)[0] else None

    def safe_inputs(self, x):
        """``(u, has)`` for the rows of ``x``: the inputs of :meth:`control` where ``has``."""
        x = np.atleast_2d(np.asarray(x, float))
        has = self.contains(x)
        u = np.full((len(x), self.n_u), np.nan)
        if has.any():
            u[has] = self.control(x[has])
        return u, has

    # ------------------------------------------------------------------ records

    def _assumptions(self):
        small = (
            "the bound e of the error satisfies |J| e + s/2 <= e (checked)"
            if self.bound == "sum"
            else "the small-gain condition (2.7) holds (checked)"
        )
        out = [
            Assumption(
                "derivative_bounds",
                "the step map is defined on the safe set and all inputs and its derivatives lie "
                "in the given bounds there; a state does not change with inputs whose bounds are "
                "zero",
                parameters={"origin": self.origin},
                certified=self.certified,
            ),
            Assumption("small_gain", small, parameters={"bound": self.bound}),
            Assumption(
                "rounding",
                "the images of grid points and the small-gain test are computed in double "
                "precision without outward rounding",
                certified=False,
            ),
        ]
        if np.any(self.w_lo) or np.any(self.w_hi):
            out.append(
                Assumption(
                    "disturbance",
                    "the additive disturbance stays in [w_lo, w_hi]",
                    parameters={"w_lo": self.w_lo.tolist(), "w_hi": self.w_hi.tolist()},
                )
            )
        if self.symmetric:
            out.append(
                Assumption(
                    "same_parts",
                    "every part is a copy of the first one, so one game is solved",
                    certified=False,
                )
            )
        return tuple(out)

    def _guarantee(self, claim):
        return Guarantee(
            claim,
            assumptions=self._assumptions(),
            sources=(
                Citation(SZ19, "Defs. 1.2, 3.1, 3.2, Thm. 3.3, Prop. 1.4, Thm. 2.4"),
                Citation("tabuada2009verification", "Def. 9.6, Thm. 6.6"),
            ),
            results=("R-0157",),
            note="every part's game assumes only that the other parts stay in their shrunk "
            "safe sets [elementary]",
        )

    @property
    def guarantee(self) -> Guarantee:
        """Every state of the controlled set stays in the safe set for ever."""
        return self._guarantee(SpecificationSatisfied("safety"))

    def network_points(self, limit=2_000_000):
        """``(points, inputs)``: all grid points and all input points of the network, the products
        over the parts in C order. Refused above ``limit`` rows."""
        for sizes in ([len(p.points) for p in self.parts], [len(p.U) for p in self.parts]):
            if np.prod(np.array(sizes, float)) > limit:
                raise ValueError("the product of the parts' grids is too large to list")
        P = self._product([p.points for p in self.parts], [p.states for p in self.parts], self.n_x)
        U = self._product([p.U for p in self.parts], [p.inputs for p in self.parts], self.n_u)
        return P, U

    @staticmethod
    def _product(rows, columns, width):
        sizes = [len(r) for r in rows]
        idx = np.unravel_index(np.arange(int(np.prod(sizes))), sizes)
        out = np.zeros((len(idx[0]), width))
        for r, c, k in zip(rows, columns, idx):
            out[:, list(c)] = r[k]
        return out

    def as_abstraction(self, system) -> Abstraction:
        """The record: the finite abstraction of the network ``system`` (state set the safe box),
        composed from the parts, with an approximate alternating simulation from it to the
        network. Outputs are the states divided by the error, so the precision is 1. The abstract
        successors of :math:`(\\hat x, \\hat u)` are the grid points within half a grid step of
        :math:`f(\\hat x, \\hat u) + [w^-, w^+]`, and :math:`\\hat u` is enabled where all these
        points exist. Only for networks whose product grid can be listed."""
        P, U = self.network_points()
        sizes = [len(p.points) for p in self.parts]
        in_sizes = [len(p.U) for p in self.parts]

        def post(q, p):
            y = np.asarray(self.f(P[q][None], U[p][None]), float)
            cells = []
            for part in self.parts:
                s = list(part.states)
                lo, hi, ok = _rounded(
                    part.axes, self.step[s], y[:, s] + self.w_lo[s], y[:, s] + self.w_hi[s]
                )
                if not ok[0]:
                    return np.zeros(0, np.intp)
                axes = [np.arange(a, b + 1) for a, b in zip(lo[0], hi[0])]
                g = np.meshgrid(*axes, indexing="ij")
                shape = tuple(len(a) for a in part.axes)
                cells.append(np.ravel_multi_index([a.ravel() for a in g], shape))
            g = np.meshgrid(*cells, indexing="ij")
            return np.ravel_multi_index([a.ravel() for a in g], sizes).astype(np.intp)

        finite = FiniteTransitionSystem(
            model=OnDemandTransitions(int(np.prod(sizes)), int(np.prod(in_sizes)), post),
            time=system.time,
            output_space=Box(self.safe.lo / self.error, self.safe.hi / self.error),
            output_map=PointOutput(P / self.error),
        )
        interface = PointFeedback(U, self.feedback, P) if self.feedback.any() else InputPoints(U)
        relation = Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="inf"),
            precision=Precision(1.0),
            witness=BallWitness(P, 1.0, norm="inf", scale=self.error),
            interface=interface,
        )
        concrete = with_output(system, finite.output_space, ScaledOutput(self.error))
        g = self._guarantee(RelationHolds(relation))
        params = {"parts": len(self.parts), "bound": self.bound}
        return Abstraction(
            concrete, finite, relation, (g,), Method("small_gain", g.sources, params)
        )


def _disturbance(net, w_lo, w_hi, n, whole=True):
    """The bounds of an additive disturbance as two arrays (n,), checked. Without any (both None)
    they are zero, and the network must have no disturbance. ``whole``: they are for all states, and
    given bounds that are all zero contradict a disturbance of the network too."""
    if (w_lo is None) != (w_hi is None):
        raise ValueError("give both disturbance bounds, w_lo and w_hi, or neither")
    if net.system.n_w and (w_lo is None or whole and not (np.any(w_lo) or np.any(w_hi))):
        W = net.system.disturbance
        W = None if W is None else W.support.box_hull()
        if W is None or np.any(W.lo) or np.any(W.hi):
            raise ValueError("the network has a disturbance: give its bounds w_lo, w_hi")
    w_lo = np.broadcast_to(np.asarray(0.0 if w_lo is None else w_lo, float), (n,))
    w_hi = np.broadcast_to(np.asarray(0.0 if w_hi is None else w_hi, float), (n,))
    if not (np.all(np.isfinite(w_lo)) and np.all(np.isfinite(w_hi)) and np.all(w_lo <= w_hi)):
        raise ValueError("needs finite disturbance bounds with w_lo <= w_hi")
    return w_lo, w_hi


def _rounded(axes, step, lo, hi):
    """Index boxes of all grid points within half a step of the boxes ``[lo, hi]`` (rows), and
    whether every such point of the infinite grid exists."""
    first, last = np.empty(lo.shape, np.int64), np.empty(lo.shape, np.int64)
    ok = np.ones(len(lo), bool)
    for a, ax in enumerate(axes):
        # a point halfway between two grid points counts for both, also after rounding
        first[:, a] = np.ceil((lo[:, a] - ax[0]) / step[a] - 0.5 - 1e-9)
        last[:, a] = np.floor((hi[:, a] - ax[0]) / step[a] + 0.5 + 1e-9)
        ok &= (first[:, a] >= 0) & (last[:, a] < len(ax))
    top = np.array([len(ax) - 1 for ax in axes])
    return np.clip(first, 0, top), np.clip(last, 0, top), ok


def _feedback_bounds(J_lo, J_hi, K):
    """Entrywise bounds of :math:`J_x + J_u K`."""
    n = J_lo.shape[0]
    lo, hi = J_lo[:, :n].copy(), J_hi[:, :n].copy()
    if K.any():
        pos, neg = np.maximum(K, 0), np.minimum(K, 0)
        lo += J_lo[:, n:] @ pos + J_hi[:, n:] @ neg
        hi += J_hi[:, n:] @ pos + J_lo[:, n:] @ neg
    return lo, hi


def network_error(J_lo, J_hi, step, *, parts=None, feedback=None, bound="sum", lam=1.0, psi=0.99):
    """The error (one number per state) between a network and its grid with spacing ``step``.

    ``bound="sum"``: :math:`e = (I - \\Gamma)^{-1} s/2` with :math:`\\Gamma` the largest sizes of
    the derivatives of :math:`f(x, \\hat u + K(x - \\hat x))` in :math:`x`
    (:func:`sum_form_error`). ``bound="max"``: Thms. 3.3 and 2.4 of `swikir2019compositional`
    with :math:`V_i = \\|x_i - \\hat x_i\\|_\\infty` for the ``parts`` (state lists), ``lam`` and
    ``psi``. The sum form is never larger, as any :math:`e` kept by the max form satisfies
    :math:`\\Gamma e + s/2 \\le e` [elementary]."""
    J_lo, J_hi = np.asarray(J_lo, float), np.asarray(J_hi, float)
    n = J_lo.shape[0]
    K = np.zeros((J_lo.shape[1] - n, n)) if feedback is None else np.asarray(feedback, float)
    half = np.broadcast_to(np.asarray(step, float), (n,)) / 2 * (1 + 1e-9)
    lo, hi = _feedback_bounds(J_lo, J_hi, K)
    G = np.maximum(np.abs(lo), np.abs(hi))
    if bound == "sum":
        return sum_form_error(G, half)
    if bound != "max":
        raise ValueError("bound must be 'sum' or 'max'")
    parts = [(a,) for a in range(n)] if parts is None else [tuple(p) for p in parts]
    functions, neighbours = [], []
    for i, s in enumerate(parts):
        near = [j for j, r in enumerate(parts) if j != i and G[np.ix_(s, r)].any()]
        others = [b for j in near for b in parts[j]]
        kappa = 1 - G[np.ix_(s, s)].sum(axis=1).max()
        if not kappa > 0:
            raise CertificateError("a part is not contracting by itself (Def. 3.1)")
        drive = G[np.ix_(s, others)].sum(axis=1).max() if others else 0.0
        functions.append(max_form(kappa, drive, half[list(s)].max(), lam=lam, psi=psi))
        neighbours.append(near)
    e = compose(functions, neighbours).part_errors()
    out = np.empty(n)
    for i, s in enumerate(parts):
        out[list(s)] = e[i]
    return out


def network_safety(
    net,
    J_lo,
    J_hi,
    safe,
    U,
    step,
    inputs,
    *,
    feedback=None,
    w_lo=None,
    w_hi=None,
    bound="sum",
    lam=1.0,
    psi=0.99,
    symmetric=False,
    origin="given by the caller",
    certified=True,
) -> NetworkSafetyController:
    """Keep a network in the box ``safe`` with one controller per part.

    ``net`` is a :class:`~ddma.core.Network` in discrete time, wired from its parts
    (:func:`~ddma.core.interconnect`) or one system taken apart
    (:func:`~ddma.core.split_system`); no input may move two parts. Its step map without external
    disturbance is :math:`f(x, u)`, and what comes in addition lies in ``[w_lo, w_hi]`` (in state
    units; they may be left out only when the network has no disturbance).
    ``J_lo``, ``J_hi`` (n_x, n_x + n_u) bound the derivatives of :math:`f` on ``safe`` and all
    inputs, in the order of the network's state and input. ``U`` is the input set
    (a box, or a :class:`~ddma.core.FiniteSet` that is a product over the parts), ``step`` the grid
    spacing (a number or one per state), ``inputs`` the number of input points per axis of a box.

    1. Every state axis gets the grid :math:`\\underline s + e, \\underline s + e + \\text{step},
       \\dots \\le \\overline s - e` of the safe interval shrunk by the error :math:`e`
       (:func:`network_error`). ``feedback``: a matrix :math:`K` (n_u, n_x) that acts inside the
       parts, for the interface :math:`u = \\hat u + K(x - \\hat x)`; the input points are then
       taken in ``U`` shrunk by :math:`|K| e`.
    2. The successors of a part's point are the grid points within half a step of its image when
       the other parts are anywhere in the shrunk safe box. An input is enabled where they all
       exist.
    3. The largest safety controller of every part is computed alone.

    If all parts have winning points, the product of the controllers keeps the network in ``safe``
    (R-0157). ``symmetric=True``: all parts are copies of the first one (the caller's claim, used
    to solve one game for all). Raises :class:`~ddma.numerics.certificates.CertificateError` when
    the small-gain condition fails, and :class:`ValueError` when the error leaves no grid."""
    J_lo, J_hi = np.asarray(J_lo, float), np.asarray(J_hi, float)
    n, m = J_lo.shape[0], J_lo.shape[1] - J_lo.shape[0]
    if not (np.all(np.isfinite(J_lo)) and np.all(np.isfinite(J_hi)) and np.all(J_lo <= J_hi)):
        raise ValueError("needs finite derivative bounds with J_lo <= J_hi")
    K = np.zeros((m, n)) if feedback is None else np.asarray(feedback, float).reshape(m, n)
    step = np.broadcast_to(np.asarray(step, float), (n,)).copy()
    size = np.maximum(np.abs(J_lo), np.abs(J_hi))
    split = network_parts(net, J_lo, J_hi)
    w_lo, w_hi = _disturbance(net, w_lo, w_hi, n)
    owner = np.empty(n, int)
    for i, (s, _) in enumerate(split):
        owner[list(s)] = i
    for i, (_, c) in enumerate(split):
        if K[np.ix_(c, np.flatnonzero(owner != i))].any():
            raise ValueError("the feedback of a part may only read its own state")
    e = network_error(
        J_lo, J_hi, step, parts=[s for s, _ in split], feedback=K, bound=bound, lam=lam, psi=psi
    )
    lo, hi = np.asarray(safe.lo, float) + e, np.asarray(safe.hi, float) - e
    if np.any(lo > hi):
        raise ValueError("the error is larger than half the safe set: take a smaller step")
    axes = [a + h * np.arange(int((b - a) / h + 1e-9) + 1) for a, b, h in zip(lo, hi, step)]
    hi = np.array([a[-1] for a in axes])  # the other parts are on their grids
    points_u, u_any = _input_points(U, inputs, split, np.abs(K) @ e)

    def f(x, u):
        return net.system.step(x, u)

    done = {}
    for i, (s, c) in enumerate(split):
        if symmetric and i > 0:
            a, b = done[0], split[0]
            if len(s) != len(b[0]) or len(c) != len(b[1]):
                raise ValueError("symmetric: the parts have different sizes")
            same = (lo, hi, step, e, w_lo, w_hi)
            if any(not np.allclose(v[list(s)], v[list(b[0])], rtol=1e-9, atol=0) for v in same):
                raise ValueError("symmetric: the parts have different sets, steps or errors")
            if not np.array_equal(points_u[i], points_u[0]):
                raise ValueError("symmetric: the parts have different input points")
            done[i] = Part(s, c, a.axes, a.points, a.U, a.transitions, a.winning, a.allowed)
            continue
        part_axes = tuple(axes[a] for a in s)
        X = np.stack([g.ravel() for g in np.meshgrid(*part_axes, indexing="ij")], axis=1)
        V = points_u[i]
        y_lo, y_hi = _image(f, J_lo, J_hi, s, c, X, V, lo, hi, u_any)
        first, last, ok = _rounded(
            part_axes, step[list(s)], y_lo + w_lo[list(s)], y_hi + w_hi[list(s)]
        )
        shape = (len(X), len(V))
        T = IndexBoxTransitions(
            [len(a) for a in part_axes], ok.reshape(shape),
            first.reshape(*shape, len(s)), last.reshape(*shape, len(s)),
        )  # fmt: skip
        res = T.safety(np.ones(len(X), bool))
        done[i] = Part(s, c, part_axes, X, V, T, res.winning, res.allowed)
    return NetworkSafetyController(
        f, tuple(done[i] for i in range(len(split))), e, step, size, K, Box(safe.lo, safe.hi), U,
        w_lo, w_hi, bound, bool(symmetric), origin, bool(certified),
    )  # fmt: skip


def _input_points(U, k, split, shrink):
    """Input points per part, and one input of the network."""
    if hasattr(U, "points"):
        if np.any(shrink > 0):
            raise ValueError("a feedback needs a box of inputs")
        rows = np.unique(np.asarray(U.points, float), axis=0)
        per = [np.unique(rows[:, list(c)], axis=0) for _, c in split]
        if np.prod([float(len(p)) for p in per]) != len(rows):
            raise ValueError("the finite input set is not a product over the parts")
        return per, rows[0]
    lo, hi = np.asarray(U.lo, float) + shrink, np.asarray(U.hi, float) - shrink
    if np.any(lo > hi):
        raise ValueError("the feedback needs more input than there is: take a smaller step")
    per = []
    for _, c in split:
        ax = [np.linspace(lo[j], hi[j], int(k)) for j in c]
        g = np.meshgrid(*ax, indexing="ij")
        per.append(np.stack([a.ravel() for a in g], axis=1) if ax else np.zeros((1, 0)))
    return per, (lo + hi) / 2


def _image(f, J_lo, J_hi, s, c, X, V, lo, hi, u_any):
    """Box images of the pairs ``X x V`` of a part with the other states anywhere in
    ``[lo, hi]``: ``f`` at the corner given by the signs of the derivatives, plus the size of the
    derivative times the width for an axis whose derivative changes sign."""
    n = J_lo.shape[0]
    N = len(X) * len(V)
    base_x, base_u = np.empty((N, n)), np.tile(u_any, (N, 1))
    base_x[:, list(s)] = np.repeat(X, len(V), axis=0)
    base_u[:, list(c)] = np.tile(V, (len(X), 1))
    others = np.setdiff1d(np.arange(n), s)
    out = np.empty((N, len(s))), np.empty((N, len(s)))
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    for k, a in enumerate(s):
        up, down = J_lo[a, others] >= 0, J_hi[a, others] <= 0
        slack = np.where(up | down, 0.0, np.maximum(-J_lo[a, others], J_hi[a, others]))
        slack = float(slack @ half[others])
        for side, sign in ((0, -1), (1, 1)):
            low, high = (lo, hi) if side else (hi, lo)
            x = base_x.copy()
            x[:, others] = np.where(up, high[others], np.where(down, low[others], mid[others]))
            out[side][:, k] = np.asarray(f(x, base_u), float)[:, a] + sign * slack
    return out
