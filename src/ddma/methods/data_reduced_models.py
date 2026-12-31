"""Reduced models found from data, with a proven bound on the distance to the real system
(Samari, Nejati, Lavaei 2025; Samari, Sandberg, Johansson, Lavaei 2026).

The real system is unknown, except for its form (continuous time, or :math:`x^+` for
:math:`\\dot x` in discrete time)

.. math::

   \\dot x = A_1 x + A_2 N(x) + B u + d + M(x), \\qquad |M(x)| \\le \\bar m,

with a known basis :math:`N` and unknown :math:`A_1, A_2, B, d, M`. The reduced model
:math:`\\dot{\\hat x} = \\hat A \\hat x + \\hat B \\hat u` is chosen by the user up to the matrix
:math:`R` that gives the predicted state :math:`x_s + R \\hat x`. The input

.. math::

   u = u_s + K (x - x_s - R \\hat x) + G N(x) + \\Xi \\hat x + \\Psi \\hat u

makes the real system follow it, and :math:`V = (x - x_s - R\\hat x)^\\top P (x - x_s - R\\hat x)`
is a simulation function: it bounds the distance at all times. All matrices come from recorded
states, inputs and derivatives (successors), without a model being identified first.

Sources (theory register R-0155):

- `samari2025model`: linear, continuous time, exact data (Thm. 3.4). Its error bound (Thm. 2.5) is
  false as printed, a square root is missing; the bound here is the corrected one.
- `samari2026noisy`: a basis :math:`N`, noisy derivatives (Thm. 2), missing terms :math:`M`
  (Corollary).
- `samari2026hierarchical`: linear, discrete time, unknown disturbance (Thm. 3.3).

Theorem numbers are those of the arXiv versions.

ddma's own steps are elementary and written out in R-0155:

- the Young weights of the sources (set by hand, or found by the solver under a cap) have a
  best value in closed form, so only the rate :math:`\\kappa` (or :math:`r`) is searched;
- the equalities on the data matrices are solved exactly (null spaces) instead of up to a
  solver's tolerance, and the unknowns have at most :math:`2n + m + p + 1` rows instead of one per
  sample;
- a constant term :math:`d` is handled by an operating point found from the data;
- the solver only proposes :math:`(P, K)`. The bound is recomputed from them by eigenvalues, for
  every system consistent with the data;
- the real input and the set on which :math:`N` is bounded, both left out in the sources, are
  checked (:meth:`DataReducedModel.input_box`, :meth:`DataReducedModel.stays_inside`).

Rounding is not certified.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.statespace import LinearSystem
from ..core.system.systems import UnknownSystem
from ..core.system.timedomain import ContinuousTime, DiscreteTime
from ..numerics.certificates import CertificateError, sdp_available
from .approximate_bisimulation import LevelSetWitness, _common_output_space

__all__ = [
    "ConsistentSystems",
    "DataInterface",
    "DataReducedModel",
    "consistent_systems",
    "certified_reduced_model",
    "FreeRunController",
]

EXACT = "samari2025model"
NOISY = "samari2026noisy"
DISCRETE = "samari2026hierarchical"

#: relative tolerance of the equalities on the data matrices and of "the data are exact"
EQ_TOL = 1e-8


def _sym(X) -> np.ndarray:
    return 0.5 * (X + X.T)


def _norm(X) -> float:
    return float(np.linalg.norm(X, 2)) if np.size(X) else 0.0


def _top(X) -> float:
    return float(np.linalg.eigvalsh(_sym(X))[-1])


def _root(X) -> np.ndarray:
    """Symmetric square root of a positive semidefinite matrix (negative rounding clipped)."""
    w, V = np.linalg.eigh(_sym(X))
    return (V * np.sqrt(np.maximum(w, 0.0))) @ V.T


def _whiten(M):
    """``T`` with :math:`T^\\top M T = I`, or None when ``M`` is not positive definite. By the
    Cholesky factor, whose accuracy does not depend on the units of the rows."""
    try:
        return np.linalg.inv(np.linalg.cholesky(_sym(M))).T
    except np.linalg.LinAlgError:
        return None


def _golden(f, lo: float, hi: float, steps: int = 60) -> tuple:
    """Minimise a convex ``f`` on ``[lo, hi]``; returns the best point tried and its value."""
    g = 0.5 * (np.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    best = min((fc, c), (fd, d))
    for _ in range(steps):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
            best = min(best, (fc, c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
            best = min(best, (fd, d))
    return best[1], best[0]


# ------------------------------------------------------------------- systems consistent with data


@dataclass(frozen=True, eq=False)
class ConsistentSystems:
    """All matrices :math:`S = [B\\ A_1\\ A_2\\ d]` that explain the data (R-0155, item 2):
    :math:`(S - \\hat S) H H^\\top (S - \\hat S)^\\top \\preceq` ``slack``, with ``center``
    :math:`\\hat S = X_1 H^+` and ``gram_factor`` :math:`F`, :math:`F^\\top F = (H H^\\top)^{-1}`.
    The factor is kept, because the product loses digits when the recordings are nearly dependent.

    ``exact``: the noise bound is zero and the data fit one matrix up to rounding."""

    center: np.ndarray
    slack: np.ndarray
    gram_factor: np.ndarray
    exact: bool

    @property
    def gram_inv(self) -> np.ndarray:
        """:math:`(H H^\\top)^{-1}`."""
        return _sym(self.gram_factor.T @ self.gram_factor)

    def _loop(self, K, Pi):
        """:math:`\\hat S L` and :math:`F L` for :math:`L = [K\\Pi; \\Pi; 0]`."""
        L = np.vstack([K @ Pi, Pi])
        k = L.shape[0]
        return self.center[:, :k] @ L, self.gram_factor[:, :k] @ L

    def decay_budget(self, K, Pi, kappa: float, W) -> float:
        """The largest :math:`s` with
        :math:`S L + L^\\top S^\\top + \\kappa \\Pi + s W \\preceq 0` for every consistent
        :math:`S` (negative when the rate :math:`\\kappa` is not reached). ``W`` must be positive
        definite."""
        SL, FL = self._loop(K, Pi)
        T = _whiten(W)
        if T is None:
            return -np.inf
        base = T.T @ _sym(SL + SL.T + kappa * Pi) @ T
        if self.exact:
            return -_top(base)
        D, E = T.T @ self.slack @ T, _sym((FL @ T).T @ (FL @ T))
        c = 0.5 * np.log(max(_top(E), 1e-300) / max(_top(D), 1e-300))
        return -_golden(lambda t: _top(base + np.exp(t) * D + np.exp(-t) * E), c - 12, c + 12)[1]

    def contraction(self, K, Pi) -> float:
        """An upper bound (tight up to the line search) of
        :math:`\\|\\Pi^{-1/2} S L\\, \\Pi^{-1/2}\\|` over every consistent :math:`S`: the factor
        by which :math:`\\sqrt V` shrinks in one step."""
        SL, FL = self._loop(K, Pi)
        T = _whiten(Pi)
        if T is None:
            return np.inf
        M = T.T @ SL @ T
        if self.exact:
            return _norm(M)
        D, E = T.T @ self.slack @ T, _sym((FL @ T).T @ (FL @ T))
        c = 0.5 * np.log(max(_top(E), 1e-300) / max(_top(D), 1e-300))
        return _golden(
            lambda t: _top(np.block([[np.exp(t) * D, M], [M.T, np.exp(-t) * E]])), c - 12, c + 12
        )[1]


def consistent_systems(H, X1, noise_energy) -> ConsistentSystems:
    """The systems consistent with :math:`X_1 = S H + E`, :math:`E E^\\top \\preceq`
    ``noise_energy`` (``H`` (h, T) and ``X1`` (n, T), one column per sample).

    Raises ValueError when ``H`` does not have full row rank (the data do not fix the system) or
    when no matrix explains the data (the noise bound is too small). The recorded numbers are taken
    as exact: when their rounding (about 1e-16 of the largest terms of :math:`S H`) is not much
    smaller than the noise, add it to the noise bound."""
    H, X1 = np.atleast_2d(np.asarray(H, float)), np.atleast_2d(np.asarray(X1, float))
    Phi = _sym(np.asarray(noise_energy, float))
    rows = np.maximum(np.linalg.norm(H, axis=1), 1e-300)  # the units of the rows do not matter
    s = np.linalg.svd(H / rows[:, None], compute_uv=False)
    if H.shape[1] < H.shape[0] or s[-1] <= 1e-10 * s[0]:
        raise ValueError(
            "the recorded inputs, states and basis values are not linearly independent: "
            "collect richer data (rank condition of the sources)"
        )
    # an orthonormal basis Q of the rows of H: the residual then has no error that grows when the
    # rows are nearly dependent (subtracted twice against rounding)
    Q, R = np.linalg.qr((H / rows[:, None]).T)
    fit = X1 @ Q
    res = X1 - fit @ Q.T
    res = res - (res @ Q) @ Q.T
    factor = np.linalg.inv(R).T / rows  # H = rows R^T Q^T
    center = np.linalg.solve(R, fit.T).T / rows
    size = np.linalg.norm(X1, axis=1)
    if not np.any(Phi):
        if np.any(np.linalg.norm(res, axis=1) > EQ_TOL * size):
            raise ValueError("the data do not fit the model exactly: give a noise bound")
        return ConsistentSystems(center, np.zeros_like(Phi), factor, True)
    # each row in units of its own noise bound (or of rounding, if that is larger); a row without
    # noise may miss a linear model by EQ_TOL of its size, as for exact data
    free = np.diag(Phi) <= 0
    unit = np.maximum(np.sqrt(np.maximum(np.diag(Phi), 0.0)), EQ_TOL * size)
    zero = unit == 0  # no noise and only zeros recorded
    unit = np.where(zero, 1.0, unit)
    res = res / unit[:, None]
    slack = _sym(Phi / np.outer(unit, unit) - res @ res.T)
    if np.linalg.eigvalsh(slack + np.diag(1.0 * free))[0] < -EQ_TOL:
        raise ValueError("no system explains the data with this noise bound: it is too small")
    low = np.linalg.eigvalsh(slack)[0]
    if low < 0:  # rounding: enlarge the set, never shrink it
        slack = slack - low * np.diag(1.0 * ~zero)
    slack = slack * np.outer(unit, unit)
    return ConsistentSystems(center, slack, factor, False)


# ----------------------------------------------------------------------------------- records


@dataclass(frozen=True, eq=False)
class DataInterface:
    """The interface :math:`u = u_s + K (x - x_s - R\\hat x) + G N(x) + \\Xi\\hat x +
    \\Psi\\hat u` (`samari2026noisy`, Lemma 1; :math:`u_s, x_s` are ddma's). Implements the
    :class:`ddma.core.Interface` protocol."""

    K: np.ndarray
    G: np.ndarray
    Xi: np.ndarray
    Psi: np.ndarray
    R: np.ndarray
    x_s: np.ndarray
    u_s: np.ndarray
    basis: Callable | None = None
    name: str = field(default="data_interface", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The real input that answers the abstract input ``u_a`` at the pair ``(x_c, x_a)``."""
        x, xh = np.ravel(np.asarray(x_c, float)), np.ravel(np.asarray(x_a, float))
        u = self.u_s + self.K @ (x - self.x_s - self.R @ xh) + self.Xi @ xh
        u = u + self.Psi @ np.ravel(np.asarray(u_a, float))
        if self.basis is not None:
            u = u + self.G @ np.ravel(self.basis(x[None, :]))
        return u

    def to_dict(self) -> dict:
        """Plain-data form (the basis by its name)."""
        out = {"type": "interface", "name": self.name}
        for k in ("K", "G", "Xi", "Psi", "R", "x_s", "u_s"):
            out[k] = getattr(self, k).tolist()
        out["basis"] = None if self.basis is None else getattr(self.basis, "__name__", "basis")
        return out


@dataclass(frozen=True, eq=False)
class DataReducedModel:
    """A reduced model, its interface and its simulation function
    (:func:`certified_reduced_model`).

    - ``abstract``: the reduced :class:`~ddma.core.LinearSystem` with output
      :math:`x_s + R\\hat x` (as an affine output, see ``offset``) in ``R`` and ``x_s``;
    - ``interface``: :class:`DataInterface`;
    - ``Pi``: :math:`P^{-1}`;
    - ``rate``: :math:`\\kappa` (continuous time, :math:`\\dot V \\le -\\kappa V + \\kappa\\ell^2`)
      or :math:`r` (discrete time, :math:`\\sqrt{V^+} \\le r \\sqrt V + (1 - r)\\ell`);
    - ``level``: :math:`\\ell`. :math:`\\sqrt{V(t)} \\le \\max(\\sqrt{V(0)}, \\ell)` for all
      :math:`t` while :math:`|\\hat x| \\le` ``x_hat_max``, :math:`|\\hat u| \\le` ``u_hat_max``;
    - ``parts``: what enters the mismatch :math:`b` and how much (Euclidean norms);
    - ``systems``: the :class:`ConsistentSystems` the bound was checked for.
    """

    abstract: Any
    interface: DataInterface
    Pi: np.ndarray
    rate: float
    level: float
    parts: dict
    x_hat_max: float
    u_hat_max: float
    basis_max: float
    time: str
    systems: ConsistentSystems
    info: dict = field(default_factory=dict)

    @property
    def R(self) -> np.ndarray:
        """The matrix :math:`R` (n, r)."""
        return self.interface.R

    @property
    def P(self) -> np.ndarray:
        """The matrix :math:`P` of the simulation function."""
        return _sym(np.linalg.inv(self.Pi))

    def predicted_state(self, x_hat) -> np.ndarray:
        """:math:`x_s + R \\hat x` (rows of ``x_hat``)."""
        return self.interface.x_s + np.asarray(x_hat, float) @ self.R.T

    def value(self, x_c, x_a) -> float:
        """:math:`\\sqrt V` at the pair (real state, reduced state)."""
        e = np.ravel(x_c) - self.predicted_state(np.ravel(x_a))
        return float(np.sqrt(max(e @ np.linalg.solve(self.Pi, e), 0.0)))

    def nearest_start(self, x0) -> np.ndarray:
        """The reduced state that minimises :math:`V(x_0, \\cdot)`."""
        d = np.ravel(x0) - self.interface.x_s
        PR = np.linalg.solve(self.Pi, self.R)
        return np.linalg.solve(self.R.T @ PR, PR.T @ d)

    def _size(self, v0) -> float:
        return max(float(v0), self.level)

    def output_bound(self, v0: float = 0.0, C=None) -> float:
        """Bound of :math:`|C(x - x_s - R\\hat x)|_2` at all times, for starts with
        :math:`\\sqrt V \\le` ``v0`` (``C``: default the identity)."""
        Q = self.Pi if C is None else np.atleast_2d(C) @ self.Pi @ np.atleast_2d(C).T
        return self._size(v0) * float(np.sqrt(_top(Q)))

    def coordinate_bounds(self, v0: float = 0.0, C=None) -> np.ndarray:
        """The same for each row of ``C`` separately."""
        C = np.eye(self.Pi.shape[0]) if C is None else np.atleast_2d(np.asarray(C, float))
        return self._size(v0) * np.sqrt(np.einsum("ij,jk,ik->i", C, self.Pi, C))

    @staticmethod
    def _covered(box: Box, size: float, name: str) -> None:
        far = float(np.linalg.norm(np.maximum(np.abs(box.lo), np.abs(box.hi))))
        if not far <= size * (1 + 1e-9):
            raise ValueError(
                f"the box of {name} reaches |{name}| = {far:g}, the bounds hold up to {size:g}"
            )

    def input_box(self, x_hat: Box, u_hat: Box, v0: float = 0.0, basis_abs=None) -> Box:
        """A box that contains every real input while :math:`\\hat x, \\hat u` stay in the given
        boxes (ValueError if these are not within ``x_hat_max``, ``u_hat_max``).
        ``basis_abs``: bounds of :math:`|N_i(x)|` (default ``basis_max`` for the norm)."""
        self._covered(x_hat, self.x_hat_max, "x_hat")
        self._covered(u_hat, self.u_hat_max, "u_hat")
        f = self.interface
        c, r = f.u_s.copy(), self.coordinate_bounds(v0, f.K)
        for M, S in ((f.Xi, x_hat), (f.Psi, u_hat)):
            c = c + M @ (0.5 * (S.lo + S.hi))
            r = r + np.abs(M) @ (0.5 * (S.hi - S.lo))
        if f.G.shape[1]:
            if basis_abs is None:
                r = r + np.linalg.norm(f.G, axis=1) * self.basis_max
            else:
                r = r + np.abs(f.G) @ np.asarray(basis_abs, float)
        return Box(c - r, c + r)

    def state_box(self, x_hat: Box, v0: float = 0.0) -> Box:
        """A box that contains every real state while :math:`\\hat x` stays in ``x_hat``
        (ValueError if that box is not within ``x_hat_max``)."""
        self._covered(x_hat, self.x_hat_max, "x_hat")
        c = self.predicted_state(0.5 * (x_hat.lo + x_hat.hi))
        r = np.abs(self.R) @ (0.5 * (x_hat.hi - x_hat.lo)) + self.coordinate_bounds(v0)
        return Box(c - r, c + r)

    def stays_inside(self, domain: Box, x_hat: Box, v0: float = 0.0) -> bool:
        """True when :meth:`state_box` lies in the interior of ``domain``. If :math:`N` (and
        :math:`M`) are bounded only on ``domain``, the bounds need this, and the recorded states
        must lie in ``domain`` too (not checked here; R-0155, item 6)."""
        S = self.state_box(x_hat, v0)
        return bool(np.all(S.lo > domain.lo) and np.all(S.hi < domain.hi))

    def rho_eta(self) -> tuple:
        """:math:`(\\rho, \\eta)` in the sources' inequality
        :math:`\\dot V \\le -\\kappa V + \\rho |\\hat u|^2 + \\eta` (discrete time:
        :math:`V^+ \\le r V + \\rho |\\hat u|^2 + \\eta`), at the best weights."""
        total = sum(self.parts.values())
        c = self.level**2 * (self.rate if self.time == "continuous" else 1.0 - self.rate)
        share = self.parts["input"] / total if total else 0.0
        if self.time == "discrete":
            c = self.info["cover"] ** 2 / (1.0 - self.rate)
        rho = c * share / self.u_hat_max**2 if self.u_hat_max else 0.0
        return rho, c * (1.0 - share)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "simulation_function",
            "form": "quadratic",
            "Pi": self.Pi.tolist(),
            "rate": float(self.rate),
            "level": float(self.level),
            "time": self.time,
            "interface": self.interface.to_dict(),
        }

    def _guarantees(self, relation, v0) -> tuple:
        i = self.info
        assumptions = [
            Assumption(
                "data",
                f"every sample obeys the model with an error of at most {i['noise']:.3g} "
                f"(Euclidean norm) and terms outside the basis of at most {i['missing']:.3g}",
                parameters={"samples": i["samples"]},
                certified=False,
            ),
            Assumption(
                "abstract_run",
                f"|x_hat| <= {self.x_hat_max:g} and |u_hat| <= {self.u_hat_max:g} at all times",
                certified=False,
            ),
            Assumption(
                "real_input",
                "the interface's input is applied as it is (check it with input_box)",
                certified=False,
            ),
            Assumption(
                "rounding",
                "floating-point rounding in the eigenvalue checks is not certified",
                certified=False,
            ),
        ]
        if self.interface.basis is not None:
            assumptions.append(
                Assumption(
                    "basis",
                    "the real system has the given form, with |N(x)| <= "
                    f"{self.basis_max:g} on the states it visits (check it with stays_inside)",
                    certified=False,
                )
            )
        src = {
            "discrete": Citation(DISCRETE, "Thm. 2.4, Thm. 3.3"),
            "continuous": Citation(NOISY, "Thm. 1, Thm. 2, Corollary 1"),
        }[self.time]
        sources = (src,)
        if self.time == "continuous" and self.systems.exact:
            sources = (Citation(EXACT, "Thm. 3.4 (Thm. 2.5 corrected, R-0155)"), src)
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=tuple(assumptions),
            sources=sources,
            results=("R-0155",),
            note="quadratic simulation function from data, best weights and exact equalities "
            "(R-0155: elementary, written out there)",
        )
        g_err = Guarantee(
            ErrorBound(
                metric="||x(t) - x_s - R x_hat(t)||_2 for all t through the interface",
                value=self.output_bound(v0),
            ),
            depends_on=(g_rel,),
            sources=sources,
            results=("R-0155",),
        )
        return g_rel, g_err

    def _check_system(self, system, n: int, m: int) -> None:
        """Refuse a record of the real system that this relation cannot be about."""
        if np.any(self.interface.x_s != 0):
            raise ValueError(
                "the relation is about x - x_s, not the output x of a given system: shift its "
                "state by the operating point, or leave system out"
            )
        if isinstance(system.time, ContinuousTime) != (self.time == "continuous"):
            raise ValueError("system and reduced model need the same kind of time")
        mine, theirs = (getattr(a.time, "period", None) for a in (self.abstract, system))
        if None not in (mine, theirs) and not np.isclose(mine, theirs, rtol=1e-12, atol=0):
            raise ValueError(f"system has period {theirs}, the reduced model {mine}")
        B = getattr(system, "B", None)
        dims = [(np.shape(B)[1], m)] if np.ndim(B) == 2 else []
        for space, k in ((system.state_space, n), (system.input_space, m)):
            dims.append((np.size(getattr(space, "lo", np.zeros(k))), k))
        if any(a != b for a, b in dims):
            raise ValueError(f"system must have {n} states and {m} inputs")
        D, C, out = (getattr(system, a, None) for a in ("D", "C", "output_map"))
        x = np.random.default_rng(0).normal(size=(3, n))
        same = C is None or np.array_equal(np.atleast_2d(C), np.eye(n))
        same = same and (D is None or not np.any(D))
        if same and out is not None:
            y = np.asarray(out(x), float)
            same = y.shape == x.shape and np.allclose(y, x, rtol=1e-12, atol=0)
        if not same:
            raise ValueError("the outputs of system must be its states (C = I, no feedthrough)")

    def as_abstraction(self, v0: float = 0.0, system=None) -> Abstraction:
        """The :class:`ddma.core.Abstraction` between the real system and the reduced one:
        relation kind ``simulation_function`` with the abstract system on the left, Euclidean
        output distance and precision :meth:`output_bound`. ``system``: the real system, if a
        record of it exists (default an :class:`~ddma.core.UnknownSystem`); its outputs must be its
        states, and it is refused when :math:`x_s \\ne 0`. That it is the system of the data is
        assumed, not checked. Outputs are the full
        states, measured from the operating point :math:`x_s`."""
        n, m = self.interface.K.shape[1], self.interface.K.shape[0]
        whole = Box(np.full(n, -np.inf), np.full(n, np.inf))
        if system is None:
            x_s = self.interface.x_s
            system = UnknownSystem(
                whole,
                Box(np.full(m, -np.inf), np.full(m, np.inf)),
                output_space=whole,
                time=self.abstract.time,
                output_map=(lambda x: np.asarray(x, float) - x_s),
                name="system known from data",
            )
        else:
            self._check_system(system, n, m)
        relation = Relation(
            "simulation_function",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(self.output_bound(v0)),
            witness=LevelSetWitness(self, self._size(v0)),
            interface=self.interface,
        )
        method = Method(
            "ddma.data_reduced_models",
            sources=(Citation(DISCRETE if self.time == "discrete" else NOISY),),
            parameters={"rate": float(self.rate), "level": float(self.level), "v0": float(v0)},
        )
        s_a = self.abstract
        if hasattr(system, "C"):
            s_a, system = _common_output_space(s_a, system)
        else:
            s_a = replace(s_a, output_space=system.output_space)
        return Abstraction(system, s_a, relation, self._guarantees(relation, v0), method)


# --------------------------------------------------------------------------- the data matrices


def _affine(M, rhs, what: str) -> tuple:
    """All solutions of ``M q = rhs`` as ``(q0, Z)``: :math:`q = q_0 + Z y`."""
    U_, s, Vt = np.linalg.svd(M, full_matrices=True)
    k = int(np.sum(s > 1e-11 * max(s[0] if s.size else 0.0, 1e-300)))
    q0 = Vt[:k].T @ ((U_[:, :k].T @ rhs) / s[:k, None])
    if np.linalg.norm(M @ q0 - rhs) > EQ_TOL * max(np.linalg.norm(rhs), 1e-300):
        raise ValueError(what)
    return q0, Vt[k:].T


def _solve(prob) -> bool:
    import warnings

    import cvxpy as cp

    # SCS is the second choice, for solver failures only: it can run for minutes, hence the limit
    # tight tolerances: the bound is checked afterwards and loses what the solver leaves open
    tight = {"tol_feas": 1e-10, "tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9}
    for s, opts in (("CLARABEL", tight), ("SCS", {"max_iters": 5000})):
        if s not in cp.installed_solvers():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prob.solve(solver=s, **opts)
        except Exception:  # solver failure: try the next one
            continue
        if prob.status in ("optimal", "optimal_inaccurate"):
            return True
        if prob.status in ("infeasible", "unbounded"):  # a clear answer: no second opinion
            return False
    return False


@dataclass
class _Data:
    """Data matrices projected on their joint row space (norms and products are unchanged)."""

    X1: np.ndarray
    U: np.ndarray
    X: np.ndarray
    N: np.ndarray
    one: np.ndarray  # (1, k) with an offset, else (0, k)

    @property
    def fixed(self):
        """The rows that a steering column must not move: basis values and the constant."""
        return np.vstack([self.N, self.one])


def _project(X1, U, X, N, one) -> _Data:
    S = np.vstack([X1, U, X, N, one])
    scale = np.linalg.norm(S, axis=1, keepdims=True)
    _, s, Vt = np.linalg.svd(S / np.where(scale > 0, scale, 1.0), full_matrices=False)
    V = Vt[s > 1e-13 * s[0]].T
    return _Data(X1 @ V, U @ V, X @ V, N @ V, one @ V)


def _cancel_basis(d: _Data, weight, noise_w):
    """``Q1`` with ``X Q1 = 0``, ``N Q1 = I``: smallest ``|X1 Q1| + noise |Q1|``."""
    p, k = d.N.shape[0], d.X.shape[1]
    if p == 0:
        return np.zeros((k, 0))
    M = np.vstack([d.X, d.N, d.one])
    rhs = np.vstack([np.zeros((d.X.shape[0], p)), np.eye(p), np.zeros((d.one.shape[0], p))])
    q0, Z = _affine(M, rhs, "the basis values are not independent of the states in the data")
    if Z.shape[1] == 0:
        return q0
    import cvxpy as cp

    y = cp.Variable((Z.shape[1], p))
    Q = q0 + Z @ y
    cost = cp.sigma_max(weight @ d.X1 @ Q)
    if noise_w > 0:  # |Q1| = |[r; y]|, since q0 = (orthonormal) r is orthogonal to Z
        cost = cost + noise_w * cp.sigma_max(cp.vstack([np.linalg.qr(q0)[1], y]))
    if not _solve(cp.Problem(cp.Minimize(cost))):
        raise CertificateError("the solver found no input that cancels the basis terms")
    return q0 + Z @ y.value


def _steer(d: _Data, A_hat, B_hat, anchor, weight, noise_w, x_max, u_max):
    """``Q2`` and ``Q3``: reduction and feed-forward (R-0155, item 3)."""
    n, k = d.X.shape
    r, q = B_hat.shape
    C, M = anchor
    free = d.fixed
    # vec by columns of Q2: (I_r x X1) - (A_hat^T x X), (I_r x N), (I_r x C X)
    rows = np.vstack(
        [
            np.kron(np.eye(r), d.X1) - np.kron(A_hat.T, d.X),
            np.kron(np.eye(r), free),
            np.kron(np.eye(r), C @ d.X),
        ]
    )
    rhs = np.concatenate([np.zeros(n * r + free.shape[0] * r), np.ravel(M, order="F")])
    scale = np.maximum(np.linalg.norm(rows, axis=1), 1e-300)
    q2, Z2 = _affine(
        rows / scale[:, None],
        (rhs / scale)[:, None],
        "no reduced model with this A_hat and anchor: A R - R A_hat = -B Xi has no solution "
        "with C R = M (Lemma 3.7 of samari2025model)",
    )
    q3, Z3 = _affine(np.vstack([d.X, free]), np.zeros((n + free.shape[0], q)), "")
    import cvxpy as cp

    y2, y3 = cp.Variable(max(Z2.shape[1], 1)), cp.Variable((max(Z3.shape[1], 1), q))
    v2 = q2[:, 0] + Z2 @ y2 if Z2.shape[1] else cp.Constant(q2[:, 0])
    Q2 = cp.reshape(v2, (k, r), order="F")
    Q3 = Z3 @ y3 if Z3.shape[1] else cp.Constant(np.zeros((k, q)))
    cost = u_max * cp.sigma_max(weight @ (d.X1 @ Q3 - d.X @ Q2 @ B_hat))
    if noise_w > 0:
        cost = cost + noise_w * (x_max * cp.sigma_max(Q2) + u_max * cp.sigma_max(Q3))
    cost = cost + 1e-9 * (cp.sum_squares(y2) + cp.sum_squares(y3))  # one solution, not many
    if not _solve(cp.Problem(cp.Minimize(cost))):
        raise CertificateError("the solver found no reduction matrix")
    a = q2[:, 0] + (Z2 @ y2.value if Z2.shape[1] else 0.0)
    b = Z3 @ y3.value if Z3.shape[1] else np.zeros((k, q))
    return a.reshape((k, r), order="F"), b


def _operating_point(d: _Data, discrete: bool, target):
    """``q`` with ``1 q = 1``, ``N q = 0``, steady, ``C X q = y`` of least norm."""
    n, k = d.X.shape
    if d.one.shape[0] == 0:
        return np.zeros(k)
    C, y = target
    M = np.vstack([d.X1 - d.X if discrete else d.X1, d.fixed, C @ d.X])
    rhs = np.concatenate([np.zeros(n + d.N.shape[0]), [1.0], y])
    scale = np.maximum(np.linalg.norm(M, axis=1), 1e-300)
    return _affine(
        M / scale[:, None], (rhs / scale)[:, None], "no operating point with this output"
    )[0][:, 0]


# ------------------------------------------------------------------------ the simulation function


def _propose(cs: ConsistentSystems, m: int, W, rate, discrete, outputs, feedback_max, sizes):
    """``(K, Pi)`` from the semidefinite program at one rate, or None (R-0155, item 4)."""
    import cvxpy as cp

    n = W.shape[0]
    k = m + n
    # everything below is in units of the recorded states (sizes), undone at the end
    lift = np.concatenate([np.ones(m), sizes])
    center = cs.center[:, :k] * lift / sizes[:, None]
    factor = cs.gram_factor[:, :k] * lift
    both = np.outer(sizes, sizes)
    W, outputs = W / both, outputs * sizes
    unit = _top(W)
    W = W / unit  # Pi is found in these units: the program is homogeneous
    outputs = outputs / _norm(outputs)
    Pi, Y = cp.Variable((n, n), symmetric=True), cp.Variable((m, n))
    t, tau = cp.Variable(), cp.Variable(nonneg=True)
    L = cp.vstack([Y, Pi])
    SL = center @ L
    slack = cs.slack / both
    size = 1.0 if cs.exact else (_top(slack) or 1.0)
    slack = slack / size
    _, sv, Vt = np.linalg.svd(factor, full_matrices=False)
    J = np.sqrt(size) * (Vt.T * sv) @ Vt  # symmetric, J J = size * (H H^T)^{-1}
    cons = [outputs @ Pi @ outputs.T << t * np.eye(outputs.shape[0])]
    if discrete:
        cons.append(Pi >> W)
        a, b = rate * Pi, rate * Pi
        if cs.exact:
            cons.append(cp.bmat([[a, SL], [SL.T, b]]) >> 0)
        else:
            Z = np.zeros((n, k))
            big = [
                [a - tau * slack, SL, Z],
                [SL.T, b, (J @ L).T],
                [Z.T, J @ L, tau * np.eye(k)],
            ]
            cons.append(cp.bmat(big) >> 0)
        scale = 1.0 - rate
    else:
        # a floor: without it the best Pi is often singular and the gain K grows without limit
        cons.append(Pi >> 1e-5 * np.trace(W) * np.eye(n))
        top = SL + SL.T + rate * Pi + W
        if cs.exact:
            cons.append(top << 0)
        else:
            cons.append(cp.bmat([[top + tau * slack, (J @ L).T], [J @ L, -tau * np.eye(k)]]) << 0)
        scale = float(np.sqrt(rate))
    if feedback_max is not None:
        for i, g in enumerate(feedback_max):
            y = cp.reshape(Y[i, :], (1, n), order="C")
            if np.isinf(g):
                continue
            y = y * float(np.sqrt(unit) / (float(g) * scale))  # row divided by the limit
            cons.append(cp.bmat([[Pi, y.T], [y, np.eye(1)]]) >> 0)
    if not _solve(cp.Problem(cp.Minimize(t), cons)) or Pi.value is None:
        return None
    Pv = _sym(Pi.value)
    if np.linalg.eigvalsh(Pv)[0] <= 0:
        return None
    return Y.value @ np.linalg.inv(Pv) / sizes, unit * Pv * both


def _cover(channels, state_sizes) -> np.ndarray:
    """``W`` with :math:`b b^\\top \\preceq W` for every :math:`b = \\sum_j b_j`,
    :math:`b_j b_j^\\top \\preceq M_j` (Cauchy-Schwarz, R-0155, item 3)."""
    sizes = [np.sqrt(max(_top(M), 0.0)) for M in channels]
    W = sum(M / a for M, a in zip(channels, sizes) if a > 0) * sum(sizes)
    unit = np.diag(state_sizes**2)  # a small definite part, in units of the recorded states
    return _sym(W) + 1e-9 * np.sum(np.diag(W) / state_sizes**2) * unit


def _level(cs, K, Pi, rate, discrete, W, channels):
    """``(rate, level)`` checked by eigenvalues for every consistent system, or None."""
    if not discrete:
        s = cs.decay_budget(K, Pi, rate, W)
        return (rate, 1.0 / np.sqrt(rate * s)) if s > 0 else None
    r = cs.contraction(K, Pi)
    if not r < 1.0:
        return None
    T = _whiten(Pi)
    parts = sum(np.sqrt(max(_top(T.T @ M @ T), 0.0)) for M in channels)
    return r, min(parts, np.sqrt(_top(T.T @ W @ T))) / (1.0 - r)


def _noise_matrix(noise, n: int) -> np.ndarray:
    a = np.asarray(noise, float)
    if a.ndim == 0:
        if not (np.isfinite(a) and a >= 0):
            raise ValueError("noise must be a finite bound >= 0")
        return float(a) ** 2 * np.eye(n)
    if a.shape != (n, n) or not np.allclose(a, a.T) or np.linalg.eigvalsh(_sym(a))[0] < -1e-12:
        raise ValueError(f"noise must be a number or a positive semidefinite ({n}, {n}) matrix")
    return _sym(a)


def certified_reduced_model(
    states,
    inputs,
    images,
    A_hat,
    B_hat,
    *,
    anchor,
    x_hat_max: float,
    u_hat_max: float,
    time: str = "continuous",
    noise=0.0,
    missing: float = 0.0,
    basis: Callable | None = None,
    basis_max: float = 0.0,
    operating_point=None,
    outputs=None,
    feedback_max=None,
    rates=None,
    period: float | None = None,
) -> DataReducedModel:
    """A reduced model with a proven error bound, from data (R-0155).

    Parameters
    ----------
    states, inputs : (T, n) and (T, m) arrays, one row per sample.
    images : (T, n) array: the derivatives (continuous time) or the successors (discrete time).
    A_hat, B_hat : the reduced model (r, r), (r, q), chosen by the user.
    anchor : ``(C, M)``: :math:`C R = M` is required. It fixes the meaning of
        :math:`\\hat x` (for :math:`M = I`, the outputs :math:`C (x - x_s)` are predicted by
        :math:`\\hat x` itself) and excludes :math:`R = 0`.
    x_hat_max, u_hat_max : bounds of :math:`|\\hat x|_2` and :math:`|\\hat u|_2` along the runs of
        the reduced model.
    time : ``"continuous"`` (`samari2025model`, `samari2026noisy`) or ``"discrete"``
        (`samari2026hierarchical`).
    noise : bound of the error of each sample, a number :math:`\\varepsilon` (:math:`|e| \\le
        \\varepsilon`) or a matrix :math:`D` (:math:`e e^\\top \\preceq D`). In continuous
        time it is the error of the recorded derivative; in discrete time it is a disturbance of
        the system itself, which also acts later.
    missing : bound :math:`\\bar m` of terms :math:`M(x)` of the dynamics that the basis lacks.
    basis, basis_max : :math:`N` (maps (k, n) states to (k, p) values) and a bound of
        :math:`|N(x)|_2` on the states that are visited (see
        :meth:`DataReducedModel.stays_inside`).
    operating_point : ``(C, y)`` when the dynamics have an unknown constant term :math:`d`: a
        steady state with :math:`C x_s = y` is found from the data.
    outputs : (k, n) matrix :math:`C`: minimise the bound of :math:`|C (x - x_s - R \\hat x)|`
        instead of that of the full state.
    feedback_max : (m,) bounds of the feedback part :math:`|K_i (x - x_s - R \\hat x)|` for
        starts with :math:`\\sqrt V \\le` ``level`` (checked). Without it the gain :math:`K` can be
        very large: the best bound then trades error for input.
    rates : rates to try, :math:`\\kappa` or :math:`r \\in (0, 1)`; default: a coarse search
        refined twice.
    period : sampling period of the reduced model's time domain (discrete time).

    With exact data the function refuses an :math:`\\hat A` that the inputs cannot produce. With
    noisy data such a choice can pass, with a very large ``info["norms"]["Q2"]`` and a bound that is
    right but useless: look at ``parts["reduction"]``.

    Raises ValueError when the data or the choice of :math:`\\hat A` admit no model, and
    :class:`~ddma.numerics.certificates.CertificateError` when no rate gives a checked bound."""
    if not sdp_available():
        raise ImportError("certified_reduced_model needs CVXPY: pip install ddma[sdp]")
    if time not in ("continuous", "discrete"):
        raise ValueError("time must be 'continuous' or 'discrete'")
    discrete = time == "discrete"
    X, U, X1 = (np.atleast_2d(np.asarray(a, float)) for a in (states, inputs, images))
    if not (X.shape[0] == U.shape[0] == X1.shape[0] and X.shape == X1.shape):
        raise ValueError("states, inputs and images need one row per sample")
    T, n = X.shape
    m = U.shape[1]
    A_hat, B_hat = (np.atleast_2d(np.asarray(a, float)) for a in (A_hat, B_hat))
    r, q = B_hat.shape
    if A_hat.shape != (r, r) or r > n:
        raise ValueError("A_hat must be (r, r) and B_hat (r, q) with r <= n")
    C, M = (np.atleast_2d(np.asarray(a, float)) for a in anchor)
    if C.shape[1] != n or M.shape != (C.shape[0], r):
        raise ValueError("anchor must be (C, M) with C (c, n) and M (c, r)")
    if np.linalg.matrix_rank(M) < r:
        raise ValueError("the anchor must have rank r, else a direction of x_hat may be lost")
    x_max, u_max = float(x_hat_max), float(u_hat_max)
    if not (np.isfinite(x_max) and np.isfinite(u_max) and x_max > 0 and u_max > 0):
        raise ValueError("x_hat_max and u_hat_max must be positive and finite")
    m_bar, n_max = float(missing), float(basis_max)
    if not (m_bar >= 0 and n_max >= 0 and np.isfinite(m_bar) and np.isfinite(n_max)):
        raise ValueError("missing and basis_max must be finite and >= 0")
    if basis is None:
        N = np.zeros((T, 0))
    else:
        N = np.asarray(basis(X), float)
        if N.shape[:1] != (T,) or N.ndim != 2:
            raise ValueError("basis must map (k, n) states to (k, p) values")
        if n_max == 0:
            raise ValueError("give basis_max, a bound of |N(x)| on the states that are visited")
        seen = float(np.linalg.norm(N, axis=1).max())
        if seen > n_max * (1 + 1e-12):
            raise ValueError(f"basis_max is too small: the data contain |N(x)| = {seen:g}")
    if not all(np.all(np.isfinite(a)) for a in (X, U, X1, N)):
        raise ValueError("the data must be finite")
    one = np.ones((1, T)) if operating_point is not None else np.zeros((0, T))
    D1 = _noise_matrix(noise, n)
    # noise and missing terms in the data together (samari2026noisy, Corollary)
    e, z = np.sqrt(_top(D1)), m_bar
    if z == 0:
        Phi = T * D1
    elif e == 0:
        Phi = T * z**2 * np.eye(n)
    else:
        Phi = T * ((1 + z / e) * D1 + (1 + e / z) * z**2 * np.eye(n))
    phi_root = _root(Phi)

    H = np.vstack([U.T, X.T, N.T, one])
    cs = consistent_systems(H, X1.T, Phi)
    d = _project(X1.T, U.T, X.T, N.T, one)
    out = np.eye(n) if outputs is None else np.atleast_2d(np.asarray(outputs, float))
    if out.shape[1] != n:
        raise ValueError(f"outputs must have {n} columns")
    if feedback_max is not None:
        feedback_max = np.broadcast_to(np.asarray(feedback_max, float), (m,))
        if not np.all(feedback_max > 0):
            raise ValueError("feedback_max must be positive (inf: no limit for that input)")
    target = None
    if operating_point is not None:
        Cs, ys = operating_point
        target = (np.atleast_2d(np.asarray(Cs, float)), np.atleast_1d(np.asarray(ys, float)))
    q_s = _operating_point(d, discrete, target)

    def columns(weight):
        nw = _norm(weight @ phi_root)
        return _cancel_basis(d, weight, nw), *_steer(
            d, A_hat, B_hat, (C, M), weight, nw, x_max, u_max
        )

    def channels_of(Q1, Q2, Q3):
        F1, F3 = d.X1 @ Q1, d.X1 @ Q3 - d.X @ Q2 @ B_hat
        reach = n_max * _norm(Q1) + x_max * _norm(Q2) + u_max * _norm(Q3) + _norm(q_s[:, None])
        ch = [n_max**2 * F1 @ F1.T, u_max**2 * F3 @ F3.T, reach**2 * Phi]
        if discrete:
            ch.append(D1)
        ch.append(m_bar**2 * np.eye(n))
        pn = _norm(phi_root)
        parts = {
            "basis": n_max * (_norm(F1) + pn * _norm(Q1)),
            "input": u_max * (_norm(F3) + pn * _norm(Q3)),
            "reduction": x_max * pn * _norm(Q2),
            "operating_point": pn * _norm(q_s[:, None]),
            "disturbance": (e if discrete else 0.0) + m_bar,
        }
        # a floor for the case b = 0 (exact data, input matched): rounding size
        tiny = 1e-12 * max(_norm(d.X @ Q2) * x_max, _norm(d.X @ Q2 @ B_hat) * u_max)
        ch.append(tiny**2 * np.eye(n))
        parts["rounding"] = tiny
        return ch, parts

    def attempt(cols, W, ch, rate):
        limit = feedback_max
        for _ in range(4):  # the checked level can exceed the solver's: tighten and repeat
            got = _propose(cs, m, W, rate, discrete, out, limit, sizes)
            if got is None:
                return None
            K, Pi = got
            res = _level(cs, K, Pi, rate, discrete, W, ch)
            if res is None:
                return None
            if feedback_max is None:
                break
            size = res[1] * np.sqrt(np.einsum("ij,jk,ik->i", K, Pi, K))
            if np.all(size <= feedback_max * (1 + 1e-9)):
                break
            limit = limit * np.minimum(1.0, 0.98 * feedback_max / np.maximum(size, 1e-300))
        else:
            return None
        bound = res[1] * float(np.sqrt(_top(out @ Pi @ out.T)))
        return bound, K, Pi, *res

    sizes = np.sqrt(np.mean(X**2, axis=0))  # not 0: X has full rank
    tried: list = []

    def search(cols, W, ch, grid):
        best = None
        for rate in grid:
            a = attempt(cols, W, ch, float(rate))
            tried.append((float(rate), None if a is None else a[0]))
            if a is not None and (best is None or a[0] < best[1][0]):
                best = (float(rate), a)
        return best

    if rates is not None:
        grid = np.atleast_1d(np.asarray(rates, float))
        if np.any(grid <= 0) or (discrete and np.any(grid >= 1)):
            raise ValueError("rates must be positive (and below 1 in discrete time)")
    elif discrete:
        grid = np.array([0.3, 0.5, 0.65, 0.8, 0.9, 0.96, 0.99])
    else:
        size = np.abs(np.linalg.eigvals(cs.center[:, m : m + n])).max()
        grid = (size if size > 0 else 1.0) * np.geomspace(0.01, 3.0, 8)
    # first guess of the norm: the one of the objective, or else the units of the recorded states
    cols = columns(np.eye(n) if outputs is None else np.diag(sizes.min() / sizes))
    ch, parts = channels_of(*cols)
    W = _cover(ch, sizes)
    best = search(cols, W, ch, grid)
    if best is None:
        raise CertificateError("no rate gave a checked simulation function")
    if rates is None:
        for shrink in (1.0, 0.4):  # refine around the best rate
            c = best[0]
            if discrete:
                near = 1 - (1 - c) * np.exp(np.array([-0.4, 0.4]) * shrink)
                near = near[near > 0]
            else:
                near = c * np.exp(np.array([-0.4, 0.4]) * shrink)
            new = search(cols, W, ch, near)
            if new is not None and new[1][0] < best[1][0]:
                best = new
    state = (best, cols, ch, parts)
    # one more pass with the norm of the simulation function found
    w, V = np.linalg.eigh(best[1][2])
    if w[0] > 0:  # false only by rounding
        cols2 = columns((V * np.sqrt(w[0] / w)) @ V.T)
        ch2, parts2 = channels_of(*cols2)
        new = search(cols2, _cover(ch2, sizes), ch2, [best[0]])
        if new is not None and new[1][0] < best[1][0]:
            state = (new, cols2, ch2, parts2)
    (_, (bound, K, Pi, rate, level)), (Q1, Q2, Q3), ch, parts = state
    w, V = np.linalg.eigh(Pi)
    T_ = V / np.sqrt(w)
    x_s, u_s = d.X @ q_s, d.U @ q_s
    itf = DataInterface(K, d.U @ Q1, d.U @ Q2, d.U @ Q3, d.X @ Q2, x_s, u_s, basis)

    def whole(k):
        return Box(np.full(k, -np.inf), np.full(k, np.inf))

    if discrete:
        clock = DiscreteTime() if period is None else DiscreteTime(period=period)
    else:
        clock = ContinuousTime()
    abstract = LinearSystem(
        A=A_hat, B=B_hat, C=itf.R, state_space=whole(r), input_space=whole(q), time=clock,
        name=f"reduced model from data ({r} of {n} states)",
    )  # fmt: skip
    info = {
        "samples": T,
        "noise": float(e),
        "missing": m_bar,
        "tried": tuple(tried),
        "norms": {"Q1": _norm(Q1), "Q2": _norm(Q2), "Q3": _norm(Q3)},
        "bound": bound,
        "cover": float(np.sqrt(_top(T_.T @ _cover(ch, sizes) @ T_))),  # sup |b| in the norm of Pi
    }
    return DataReducedModel(
        abstract, itf, Pi, rate, level, parts, x_max, u_max, n_max, time, cs, info
    )


# --------------------------------------------------------------------- a controller without a grid


@dataclass(eq=False)
class FreeRunController:
    """Keep the outputs :math:`C x` of a discrete-time system in a box by letting the reduced
    model run on its own, :math:`\\hat x^+ = \\hat A \\hat x`, and making the real system follow
    it through the interface (:math:`\\hat u = 0`; R-0155, item 7).

    For a start :math:`x_0` the reduced model starts at
    :meth:`DataReducedModel.nearest_start`. The outputs, the inputs and :math:`|\\hat x|` are then
    known up to a radius that shrinks by the factor ``model.rate`` per step down to
    ``model.level``, and :meth:`certified` checks them at every step up to ``horizon``. Same methods
    as :class:`ddma.core.RefinedController`; the memory is ``(x_hat, k)``. ``guarantee``: the
    core guarantee of the closed loop, if the caller states one."""

    model: DataReducedModel
    C: np.ndarray
    safe: Box
    U: Box
    horizon: int
    guarantee: Any = None
    measures_plant: bool = field(default=True, init=False)

    def __post_init__(self):
        if self.model.time != "discrete":
            raise ValueError("FreeRunController needs a discrete-time model")
        if self.model.interface.basis is not None:
            raise ValueError("FreeRunController does not handle a basis")
        self.C = np.atleast_2d(np.asarray(self.C, float))

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0``: outputs in ``safe`` at the steps ``0..horizon`` and
        inputs in ``U`` at the steps before, for every consistent system and disturbance."""
        x0 = np.atleast_2d(np.asarray(x0, float))
        mod, f = self.model, self.model.interface
        starts = np.array([mod.nearest_start(x) for x in x0])
        size = np.array([mod.value(x, z) for x, z in zip(x0, starts)])
        r_y = np.sqrt(np.einsum("ij,jk,ik->i", self.C, mod.Pi, self.C))
        r_u = np.sqrt(np.einsum("ij,jk,ik->i", f.K, mod.Pi, f.K))
        ok, z = np.ones(len(x0), bool), starts
        pad = 1e-9  # rounding, relative to the sizes below
        for k in range(self.horizon + 1):
            y, ry = mod.predicted_state(z) @ self.C.T, size[:, None] * r_y
            ry = ry + pad * (np.abs(y) + ry)
            ok &= np.all((y - ry >= self.safe.lo) & (y + ry <= self.safe.hi), axis=1)
            if k == self.horizon:
                break
            u, ru = f.u_s + z @ f.Xi.T, size[:, None] * r_u
            ru = ru + pad * (np.abs(u) + ru)
            ok &= np.all((u - ru >= self.U.lo) & (u + ru <= self.U.hi), axis=1)
            ok &= np.linalg.norm(z, axis=1) <= mod.x_hat_max
            size = mod.rate * size + (1.0 - mod.rate) * mod.level
            z = z @ mod.abstract.A.T
        return ok

    def controller_object(self) -> FreeRunController:
        """The controller itself (the harness asks a result for it)."""
        return self

    def start(self, x0):
        """First memory, or None when ``x0`` is not certified."""
        x0 = np.ravel(np.asarray(x0, float))
        return (self.model.nearest_start(x0), 0) if self.certified(x0)[0] else None

    def choose(self, x_c, memory=None, pick: str = "center", rng=None):
        """``(u, 0)``: the input at the measured state ``x_c`` (the reduced model has the one
        input 0); ``(None, None)`` without a memory or after the horizon."""
        if memory is None or memory[1] >= self.horizon:
            return None, None
        zero = np.zeros(self.model.abstract.B.shape[1])
        return self.model.interface.concrete_inputs(x_c, memory[0], zero), 0

    def update(self, memory, u_a=None, x_c_next=None):
        """Next memory: one step of the reduced model."""
        return self.model.abstract.A @ memory[0], memory[1] + 1
