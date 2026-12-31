"""Switched systems whose switches come late (Kido, Sedwards and Hasuo 2018).

A controller picks a mode every :math:`\\tau` seconds, but the plant changes to it up to
:math:`\\delta_0` seconds late. How far does the plant get from the one that switches on time? If
every mode forgets its initial state (incremental stability, as in
:mod:`ddma.methods.switched_symbolic`), the error made at one late switch fades before the next
one, and the total stays bounded.

**The bound of the source** (:func:`late_switch_error`; `kido2018bounding` Thm. 5.5, 6.3, A.3,
A.5). With functions :math:`V_p` of decay rate :math:`\\kappa`, :math:`V_p \\le \\mu V_{p'}`,
:math:`\\underline\\alpha \\|x - y\\| \\le V_p(x, y)`, and :math:`\\nu` a bound on the growth of
:math:`V` while the two systems are in different modes (:func:`mode_gap`), the two states at the
same time differ by at most

.. math:: \\frac{\\nu \\delta_0}{\\underline\\alpha}\\, \\frac{1 - r^k}{1 - r}, \\qquad
   r = \\mu e^{-\\kappa (\\tau - \\delta_0)},

after :math:`k` switches, for every sequence of modes. The source prints
:math:`\\mu e^{-\\kappa(\\tau - \\delta_0) k}` for :math:`r^k`; its own recursion gives
:math:`\\mu^k` (F-942).

**Models for control** (:func:`build_late_switch_model`). The source then designs on the lattice
model of the system without delay and runs the resulting sequence of modes blindly. Here the
lattice model is related to the late system itself, so a controller may read the state each period.
With a common quadratic function, :math:`f` the decay over one period and :math:`c` what one late
switch adds, :math:`V(x, q) \\le \\underline\\alpha \\varepsilon` is kept when

.. math:: f\\, \\underline\\alpha \\varepsilon + c + \\gamma \\eta \\le
   \\underline\\alpha \\varepsilon,

in one of two comparisons:

- ``compare="same_time"``: both states at :math:`k\\tau`. :math:`f = e^{-\\kappa\\tau}` and
  :math:`c = \\nu (e^{\\kappa\\delta_0} - 1) e^{-\\kappa\\tau} / \\kappa`, where :math:`\\nu` is the
  largest :math:`\\|f_p(y) - f_{p'}(y)\\|_P` near the lattice. [elementary]
- ``compare="by_event"``: the state of the plant at its own :math:`k`-th switch, at
  :math:`k\\tau + s` with :math:`0 \\le s \\le \\delta_0`, against the model at :math:`k\\tau`.
  :math:`f = e^{-\\kappa(\\tau - \\delta_0)}` and :math:`c = \\delta_0 \\sup \\|f_p\\|_P`. This is
  `kader2018symbolic` Thm. 2 for periods in :math:`[\\tau - \\delta_0, \\tau + \\delta_0]`, with
  the drift measured in the norm of :math:`V` [elementary]; the clocks are compared too, with the
  tolerance ``late`` :math:`= \\delta_0` (:class:`~ddma.core.TimeTolerance`), so goals with
  deadlines carry over (:func:`ddma.core.carry_over`).

Statements and proofs: theory register R-0292. Continuous time, affine modes
:math:`\\dot x = A_p x + b_p`; :func:`late_switch_error` takes any constants. Floating point, not
outward rounded.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.guarantee.guarantees import Assumption, RelationHolds
from .switched_symbolic import (
    SwitchedCertificate,
    SwitchedSymbolicModel,
    affine_flow,
    build_switched_model,
    switched_certificate,
)

__all__ = ["LateSwitchModel", "build_late_switch_model", "late_switch_error", "mode_gap"]

COMPARE = ("same_time", "by_event")
_DIGITS = 12  # decimals kept of a lateness, so that sums of times stay exact decimal numbers
_SAME_CLOCK = 1e-9  # rounding of clock sums


def late_switch_error(
    nu: float,
    delta0: float,
    tau: float,
    kappa: float,
    *,
    mu: float = 1.0,
    alpha: float = 1.0,
    switches: int | None = None,
) -> float:
    """The largest distance between the system that switches up to ``delta0`` late and the one that
    switches on time, at the same time and under the same sequence of modes
    (`kido2018bounding` Thm. 5.5 with a common function, ``mu`` = 1, else Thm. 6.3).

    ``nu``: bound on the growth of the function while the modes differ (:func:`mode_gap`), valid
    where the two states are during the delays; ``alpha``: the function is at least ``alpha``
    times the distance. ``switches`` :math:`k`: the bound up to the :math:`k`-th switch (Thm. A.3
    and A.5, with :math:`\\mu^k`), which needs no condition on ``mu``. By default the bound for all
    times: infinite unless :math:`\\mu e^{-\\kappa(\\tau - \\delta_0)} < 1`."""
    if not 0 <= delta0 < tau:
        raise ValueError("the delay must be at least 0 and shorter than the period")
    if not (kappa > 0 and alpha > 0 and mu >= 1 and nu >= 0):
        raise ValueError("needs kappa > 0, alpha > 0, mu >= 1 and nu >= 0")
    r = mu * np.exp(-kappa * (tau - delta0))
    if switches is None:
        if nu * delta0 == 0:
            return 0.0
        total = 1 / (1 - r) if r < 1 else np.inf
    else:
        if switches != int(switches) or switches < 0:
            raise ValueError("switches must be a whole number, 0 or more")
        total = float(np.sum(r ** np.arange(int(switches))))
    return float(nu * delta0 * total / alpha)


def _corners(box: Box) -> np.ndarray:
    lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("needs a bounded box")
    return np.stack(np.meshgrid(*zip(lo, hi), indexing="ij"), -1).reshape(-1, len(lo))


def _norm(E, P) -> np.ndarray:
    return np.sqrt(np.maximum(np.einsum("...j,jk,...k->...", E, P, E), 0.0))


def _speeds(modes, X) -> list:
    return [X @ A.T + b for A, b in modes]


def _pairs(m: int):
    return ((p, q) for p in range(m) for q in range(m) if p != q)


def _as_modes(modes) -> tuple:
    out = []
    for A, b in modes:
        A = np.atleast_2d(np.asarray(A, float))
        out.append((A, np.broadcast_to(np.asarray(b, float), (len(A),)).copy()))
    if not out:
        raise ValueError("give at least one mode (A, b)")
    return tuple(out)


def mode_gap(modes: Sequence, P, region: Box, *, same_state: bool = False) -> float:
    """How fast :math:`V_p(x, y) = \\|x - y\\|_{P_p}` can grow while the late system is still in
    another mode: the :math:`\\nu` of `kido2018bounding` (5) and (8) on the box ``region``.

    ``modes``: pairs :math:`(A_p, b_p)`; ``P``: one matrix, or one per mode. The growth is at most
    :math:`\\|f_p(x) - f_{p'}(y)\\|_{P_{p'}}`, a convex function, so its largest value over
    :math:`x, y` in ``region`` is at corners. ``same_state=True`` (one ``P`` only): the largest
    :math:`\\|f_p(y) - f_{p'}(y)\\|_P`. This smaller number is enough when the decay of :math:`V`
    in the old mode is used as well, and then only :math:`y` has to stay in ``region``
    [elementary, R-0292]: use it for :func:`late_switch_error` with one common quadratic function
    and affine modes."""
    modes, C = _as_modes(modes), _corners(region)
    P = np.asarray(P, float)
    if P.ndim == 2:
        P = np.broadcast_to(P, (len(modes), *P.shape))
    elif same_state and not all(np.array_equal(P[0], Q) for Q in P):
        raise ValueError("same_state needs one matrix P for all modes")
    F = _speeds(modes, C)
    gap = 0.0
    for p, q in _pairs(len(modes)):
        E = F[p] - F[q] if same_state else F[p][:, None] - F[q][None]
        gap = max(gap, float(_norm(E, P[q]).max()))
    return gap


def _drift_box(modes, box: Box, time: float) -> Box:
    """A box that every mode needs at least ``time`` to leave from ``box``, forwards or backwards:
    ``box`` enlarged by r with r >= time * max |f_i| on the result."""
    lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
    r = np.zeros(len(lo))
    for _ in range(100):
        big = Box(lo - r, hi + r)
        need = time * np.max([np.abs(F).max(axis=0) for F in _speeds(modes, _corners(big))], axis=0)
        if np.all(need <= r):
            return big
        r = need * (1 + 1e-6)
    raise ValueError("the delay is too long: no box holds the states during a delay")


def _per_row(modes, which, times, X) -> np.ndarray:
    """The flow of each row for its own mode and time."""
    out = np.empty_like(X)
    keys = np.column_stack([which, times])
    for key in np.unique(keys, axis=0):
        rows = np.all(keys == key, axis=1)
        A, b = modes[int(key[0])]
        out[rows] = affine_flow(A, b, float(key[1]))(X[rows]) if key[1] > 0 else X[rows]
    return out


@dataclass(frozen=True, eq=False)
class _LateWitness:
    """Relation of the clocked systems: the plant's clock is ahead by the lateness in its state,
    and the states are related by ``ball``."""

    ball: object
    delta0: float
    name: str = field(default="late_switch", init=False)

    def contains(self, z, a) -> bool:
        """Membership of a pair ``((t, (x, s)), (t_a, q))``."""
        (t, xs), (ta, q) = z, a
        xs = np.asarray(xs, float)
        return bool(
            abs(t - ta - xs[-1]) <= _SAME_CLOCK * max(1.0, abs(t))
            and 0 <= xs[-1] <= self.delta0
            and self.ball.contains(xs[:-1], q)
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "late": self.delta0}


@dataclass(eq=False)
class LateSwitchModel(SwitchedSymbolicModel):
    """The lattice model of a switched system whose switches come up to ``delta0`` late
    (:func:`build_late_switch_model`).

    States and transitions are those of the model without delay; the precision ``eps`` contains the
    delay. ``eps_delay`` is the part of ``eps`` due to the delay and ``eps_grid`` the part due to
    the lattice. :func:`~ddma.methods.switched_symbolic.switched_safety_controller` and
    :func:`~ddma.methods.switched_symbolic.switched_reach_controller` take it as any other switched
    model; their controllers read the state at :math:`k\\tau` (``"same_time"``) or at the switch
    itself (``"by_event"``), and their guarantee holds at these instants."""

    modes: tuple = ()
    delta0: float = 0.0
    compare: str = "same_time"
    decay: float = 0.0
    jump: float = 0.0
    region: Box | None = None

    @property
    def eps_delay(self) -> float:
        """The part of the precision due to the late switches."""
        return self.jump / ((1 - self.decay) * self.switched.alpha_lo)

    @property
    def eps_grid(self) -> float:
        """The part of the precision due to the lattice."""
        c = self.switched
        return c.gamma * self.eta / ((1 - self.decay) * c.alpha_lo)

    # ---------------------------------------------------------------- the late system
    def late_system(self):
        """The plant as a discrete-time system; the input is the mode, 1 to m.

        ``"same_time"``: the state at :math:`k\\tau`. The disturbance is the delay and the mode
        still running (1 to m): any mode is allowed there, which contains the real one.
        ``"by_event"``: the state :math:`(x, s)` at the :math:`k`-th switch, :math:`s` its lateness;
        the disturbance is the next lateness (12 decimals are kept). A move takes
        :math:`\\tau - s + s'`; its output is :math:`x`. It starts at a switch, with
        :math:`s = 0`."""
        from ..core import DiscreteTime, DiscreteTimeSystem
        from ..core.geometry.products import product
        from ..core.geometry.sets import FiniteSet

        n, tau, modes = len(self.domain.lo), float(self.tau), self.modes
        everywhere = Box(np.full(n, -np.inf), np.full(n, np.inf))
        names, late = FiniteSet(self.inputs), Box([0.0], [self.delta0])

        if self.compare == "same_time":

            def step(x, u, w):
                y = _per_row(modes, w[:, 1].astype(int) - 1, w[:, 0], x)
                return _per_row(modes, u[:, 0].astype(int) - 1, tau - w[:, 0], y)

            return DiscreteTimeSystem(
                step, everywhere, names, disturbance=product(late, names, names=("delay", "old")),
                n_w=2, time=DiscreteTime(tau), name="late switches, at k tau",
            )  # fmt: skip

        def step(z, u, w):
            w = np.round(w, _DIGITS)
            t = tau - z[:, n] + w[:, 0]
            return np.hstack([_per_row(modes, u[:, 0].astype(int) - 1, t, z[:, :n]), w])

        lo, hi = np.append(everywhere.lo, 0.0), np.append(everywhere.hi, self.delta0)
        return DiscreteTimeSystem(
            step, Box(lo, hi), names, disturbance=late, n_w=1, output_space=everywhere,
            output_map=lambda z: np.asarray(z)[..., :n],
            initial=Box(lo, np.append(everywhere.hi, 0.0)),
            time=DiscreteTime(None), name="late switches, at the switches",
        )  # fmt: skip

    # ---------------------------------------------------------------- relation and guarantee
    def relation(self):
        """The model on the left, modes as shared labels, :math:`V(x, q) \\le \\underline\\alpha
        \\varepsilon`; with ``"by_event"`` also the clocks: the plant's is at most ``delta0``
        late. One-sided: it says nothing about controllers that do not exist."""
        from dataclasses import replace

        from ..core import Precision, TimedError, TimedOutputs, TimeTolerance

        r = replace(super().relation(), two_sided=False)
        if self.compare == "same_time":
            return r
        return replace(
            r,
            output_match=TimedOutputs(r.output_match),
            precision=Precision(TimedError(float(self.eps), TimeTolerance(late=self.delta0))),
            witness=_LateWitness(r.witness, float(self.delta0)),
        )

    def as_abstraction(self, system=None, mode_inputs=None):
        """The record from :meth:`late_system` to this model, with a clock on both sides for
        ``"by_event"`` (:func:`~ddma.core.with_clock`). It takes no ``system``: the plant follows
        from the modes and the delay."""
        from ..core import (
            Abstraction,
            DiscreteTime,
            FiniteTransitionSystem,
            Method,
            PointOutput,
            with_clock,
        )

        if system is not None or mode_inputs is not None:
            raise ValueError("the late system follows from the modes and the delay: give nothing")
        plant, tau = self.late_system(), float(self.tau)
        abstract = FiniteTransitionSystem(
            self, output_space=plant.output_space, output_map=PointOutput(self.points),
            time=DiscreteTime(tau), name="T_symb",
        )  # fmt: skip
        if self.compare == "by_event":
            n = len(self.domain.lo)

            def duration(z, u, w):  # an exact decimal number, as the clocks are compared so
                return round(tau - float(z[n]) + round(float(w[0]), _DIGITS), _DIGITS)

            plant = with_clock(plant, duration)
            abstract = with_clock(abstract)
        g = self.guarantee
        method = Method(
            "ddma.late_switches",
            tuple(g.sources),
            {"eps": self.eps, "eta": self.eta, "delta0": self.delta0, "compare": self.compare},
        )
        return Abstraction(plant, abstract, g.claim.relation, (g,), method)

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0292)."""
        c, event = self.switched, self.compare == "by_event"
        assumptions = (
            Assumption(
                "late_switches",
                f"the plant changes to the mode chosen for k tau at some time in [k tau, k tau + "
                f"{self.delta0:.6g}], once, and stays in it until the next change; no change is "
                "lost",
                certified=False,
            ),
            Assumption(
                "reading",
                "the controller reads the exact state "
                + ("at the switch, and the mode acts at once" if event else "at k tau"),
                certified=False,
            ),
            Assumption(
                "affine_modes", "each mode is dx/dt = A_p x + b_p on all of R^n", certified=False
            ),
            Assumption(
                "certificate",
                f"common V = ||x - x'||_P, decay rate {c.rate:.6g} (eigenvalues for every mode)",
                parameters={"method": c.method},
            ),
            Assumption(
                "precision",
                f"decay {self.decay:.6g} per move, a late switch adds at most {self.jump:.6g} "
                f"to V (corners of a box that holds the model during a delay), gamma eta = "
                f"{c.gamma * self.eta:.6g}: eps = {self.eps:.6g} is kept",
            ),
            Assumption(
                "flow_error",
                f"the computed flow is within rho = {self.flow_error:.3g} of the true flow",
                certified=self.flow_error_certified,
            ),
        )
        kader = Citation("kader2018symbolic", "Thm. 2")
        kido = Citation("kido2018bounding", "Def. 3.3, Thm. 5.5")
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=assumptions,
            sources=(kader, kido) if event else (kido, kader),
            results=("R-0292",),
            status="new_unproven",
            note="switches up to delta0 late, states compared "
            + (
                "switch by switch: Kader, Girard and Saoud 2018, Thm. 2, with the drift in the "
                "norm of V and the clock added by ddma [elementary]; time counts from the first "
                "switch"
                if event
                else "at k tau; the proof of Kader, Girard and Saoud 2018, Thm. 2, with the late "
                "switch as the error of a step [elementary, not in a source]"
            ),
        )


def build_late_switch_model(
    modes: Sequence,
    domain: Box,
    tau: float,
    delta0: float,
    *,
    eps: float | None = None,
    eta: float | None = None,
    certificate: SwitchedCertificate | None = None,
    compare: str = "same_time",
    flow_error: float = 0.0,
    flow_error_certified: bool = False,
    max_points: int = 5_000_000,
) -> LateSwitchModel:
    """The lattice model of ``domain`` for a switched system with switches up to ``delta0`` late
    (see the module).

    ``modes``: pairs :math:`(A_p, b_p)`; ``tau``: the period. Give the total precision ``eps``
    (then the coarsest lattice it allows) or the lattice ``eta`` (then the smallest ``eps``).
    ``certificate``: a common quadratic function (default: found by SDP); its rate is computed
    again for ``modes``. ``compare``: ``"same_time"`` or ``"by_event"``; the latter compares clocks
    as decimal numbers, so ``tau`` may have at most 12 decimals and ``delta0`` is rounded up to 12.
    ValueError when the delay alone needs more than ``eps``."""
    if compare not in COMPARE:
        raise ValueError(f"compare must be one of {COMPARE}")
    if not 0 <= delta0 < tau:
        raise ValueError("the delay must be at least 0 and shorter than the period")
    if (eps is None) == (eta is None):
        raise ValueError("give eps or eta")
    if compare == "by_event":
        if round(tau, _DIGITS) != tau:
            raise ValueError("comparing clocks needs a period tau with at most 12 decimals")
        up = round(delta0, _DIGITS)
        delta0 = up if up >= delta0 else round(up + 10.0**-_DIGITS, _DIGITS)
        if delta0 >= tau:
            raise ValueError("the delay must be shorter than the period")
    modes = _as_modes(modes)
    given = {"tau": tau} if certificate is None else {"P": list(certificate.P)}
    c = switched_certificate([A for A, _ in modes], **given)
    if not c.common:
        raise ValueError("needs one common function for all modes (late_switch_error does not)")
    P, kappa, a = c.P[0], c.rate, c.alpha_lo
    same = compare == "same_time"
    decay = float(np.exp(-kappa * (tau if same else tau - delta0)))
    room = (1 - decay) * a

    def late_part(eta):
        """What a late switch adds to V, and the box behind it."""
        if same:
            region = _drift_box(modes, domain, delta0)
            nu = mode_gap(modes, P, region, same_state=True)
            return nu * float(np.expm1(kappa * delta0)) / kappa * decay, region
        # a move of the model ends within eta of a lattice point
        box = Box(np.asarray(domain.lo, float) - eta, np.asarray(domain.hi, float) + eta)
        region = _drift_box(modes, box, delta0)
        return delta0 * max(
            float(_norm(F, P).max()) for F in _speeds(modes, _corners(region))
        ), region

    if eps is None:
        eps = max((late_part(eta)[0] + c.gamma * eta) / room, c.min_epsilon(eta, tau))
    else:
        least = late_part(0.0)[0] / room
        if not eps > least:
            raise ValueError(
                f"the late switches alone need a precision above {least:.6g}, not {eps:.6g}"
            )
        eta, high = 0.0, c.max_eta(eps, tau)
        for _ in range(60):  # the largest eta that eps allows
            mid = (eta + high) / 2
            fits = late_part(mid)[0] + c.gamma * mid <= room * eps
            eta, high = (mid, high) if fits else (eta, mid)
    jump, region = late_part(eta)
    flows = [affine_flow(A, b, tau) for A, b in modes]
    base = build_switched_model(
        flows, c, domain, eps=eps, eta=eta, tau=tau, flow_error=flow_error,
        flow_error_certified=flow_error_certified, max_points=max_points,
    )  # fmt: skip
    own = {f.name: getattr(base, f.name) for f in fields(SwitchedSymbolicModel)}
    return LateSwitchModel(
        **own, modes=modes, delta0=float(delta0), compare=compare, decay=decay, jump=float(jump),
        region=region,
    )  # fmt: skip
