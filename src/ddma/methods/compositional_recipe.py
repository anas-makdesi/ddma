"""Compositional aggregation of a network (Zamani and Arcak 2018) on the ``reach_avoid`` task.

``ddma.compositional.aggregation.reach`` (model track) applies to entries whose knowledge
declares a network (:class:`~ddma.comparison.Knowledge` ``network``) of subsystems of the
class of `zamani2018compositional` Section 6 (:math:`\\dot x_i = w_i + u_i`, internal output
:math:`x_i`): each group of states is aggregated into one abstract state with the storage
function of Section 6 (:math:`P_i = \\mathbf 1`, :math:`\\widehat M_i = I`,
:math:`K_i = -\\lambda I`, :math:`\\hat\\kappa_i = 2\\lambda`, :math:`X_i = [[0, I], [I, 0]]`;
checked by :func:`ddma.methods.compositional.storage_function`), the abstract coupling solves (4.2)
and (4.1) is checked (:func:`ddma.methods.compositional.compose`, Thm. 4.2). The reach-avoid game is
then solved on a grid abstraction of the abstract network (dimension = number of groups;
Reissig et al. 2017 growth bound, Thm. VIII.5, from the abstract system matrix) and refined
through the interface.

The source's relation is in continuous time with the interface applied continuously; the
harness runs the sampled entry (exact zero-order hold, period :math:`\\tau`, input held
constant). The run therefore uses ddma's sampled projection step (R-0053, new, reviewed; its
identities are checked in floating point only, so the result is conditional): with
:math:`\\Pi = (P^\\top P)^{-1}P^\\top` and the sampled matrices :math:`A_d, B_d` of the
concrete and :math:`\\hat A_d, \\hat B_d` of the abstract network, if
:math:`A_d P = P\\hat A_d`, :math:`B_d\\tilde R = P\\hat B_d` and
:math:`\\Pi(A_d + B_d K)(I - P\\Pi) = 0` (checked numerically), then the static controller
:math:`u = K(x - P\\Pi x) + \\tilde R\\,\\hat u(\\Pi x)` gives
:math:`\\Pi x_{k+1} = \\hat A_d \\Pi x_k + \\hat B_d \\hat u_k` exactly (the abstract state
:math:`\\Pi x` runs the sampled abstract network) and
:math:`e_{k+1} = G e_k` for :math:`e = x - P\\Pi x`, :math:`G = (I - P\\Pi)(A_d + B_d K)`, so
:math:`\\|e_k\\|_\\infty \\le \\beta \\|e_0\\|_2` with :math:`\\beta = \\sup_k \\|G^k\\|_2`
(computed as :math:`\\max_{j < k_0}\\|G^j\\|_2` for the first :math:`k_0` with
:math:`\\|G^{k_0}\\|_2 \\le 1`). A state :math:`x` is certified when :math:`\\beta\\|e_0\\|_2
\\le \\delta` (budget option ``deviation``, default 0.1) and :math:`\\Pi x` is in the winning
set of the abstract game for the specification tightened by :math:`\\delta` (each state is
its group's abstract state plus a deviation of at most :math:`\\delta`; aggregation maps
only: one 1 per row of :math:`P`) and with abstract inputs whose lifted value keeps
:math:`u` in :math:`U` for every such deviation. A design of ddma (new, no source); the
continuous-time guarantee of the source is the error bound of
:class:`ddma.methods.compositional.NetworkSimulationFunction`.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import CellSet, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import _avoid_boxes, _cells_inside, _cells_meeting
from ..comparison._core import register
from ..core import Assumption, Box, Citation, Guarantee, RelationHolds, SpecificationSatisfied
from ..core.guarantee.builders import Scope
from .grid_reach import FRR_SOURCE, REACH_SOURCE, REFINE_SOURCE, sampled_scope

ZA18 = "zamani2018compositional"
#: relative tolerance of the sampled-data identities
SAMPLED_TOL = 1e-9


def _applies(view):
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy"
    k = knowledge(view)
    if k is None or k.network is None:
        return "needs a declared network structure (knowledge 'network')"
    if "groups" not in k.network:
        return "needs subsystems with matrices and groups (the entry only names its parts)"
    if view.spec.kind != "reach_avoid" or "target" not in view.spec.sets:
        return "needs a reach-avoid specification with a target"
    if _avoid_boxes(view.spec.sets.get("avoid")) is None:
        return "needs an avoid set made of boxes"
    if not isinstance(view.spec.sets["target"], Box):
        return "needs a box target"
    if not isinstance(view.sets["X"], Box):
        return "needs a box state set"
    if sum(k.network["groups"]) != view.n_x:
        return "the declared groups do not cover the state"
    if getattr(view.time, "period", None) is None:
        return "needs the sampled entry (a sampling period)"
    return _exact_linear(view.system) or _declared_network_matches(view, k.network)


def _declared_network_matches(view, net_data):
    """Why the declared decomposition is not the entry, or ``None``: the network of the
    declared subsystems and coupling (Zamani and Arcak 2018, Def. 4.1), read in its closed
    linear form :func:`~ddma.methods.compositional.interconnect` (tested equal to the core
    :class:`~ddma.core.Network` that :func:`~ddma.methods.compositional.network` builds),
    sampled with the entry's period (exact zero-order hold), must give the entry's sampled
    matrices (relative tolerance 1e-9), so the method abstracts the entry and not only the
    declared parts."""
    from .compositional import LinearSubsystem, interconnect

    try:
        subs = [LinearSubsystem(d["A"], d["B"], d["C1"], d["C2"], d["D"])
                for d in net_data["subsystems"]]  # fmt: skip
        lin = interconnect(subs, np.asarray(net_data["coupling"], float))
    except (KeyError, ValueError) as exc:
        return f"the declared network is not of the form of Zamani and Arcak 2018: {exc}"
    A, B = np.asarray(view.system.A, float), np.asarray(view.system.B, float)
    if lin.A.shape != A.shape or lin.B.shape != B.shape:
        return "the declared network has other dimensions than the entry"
    Ad, Bd = _zoh(lin.A, lin.B, float(view.time.period))
    gap = max(
        np.abs(Ad - A).max() / (1 + np.abs(A).max()), np.abs(Bd - B).max() / (1 + np.abs(B).max())
    )
    if gap > 1e-9:
        return f"the declared network is not the entry (sampled matrices differ by {gap:.2g})"
    return None


def _exact_linear(system):
    """Why the sampled projection step (R-0053) does not apply, or ``None``.

    The step needs the entry to be exactly :math:`x^+ = A_d x + B_d u`: no disturbance
    (:math:`E w`) and no offset (:math:`c`); otherwise neither :math:`z = \\Pi x` nor the
    non-increase of the deviation measure holds."""
    if getattr(system, "A", None) is None or getattr(system, "B", None) is None:
        return "needs a linear entry (A, B)"
    E = getattr(system, "E", None)
    if E is not None and np.any(np.asarray(E, float) != 0) and (system.n_w or 0) > 0:
        return "the sampled projection step needs a plant without disturbance (E = 0)"
    c = getattr(system, "c", None)
    if c is not None and np.any(np.asarray(c, float) != 0):
        return "the sampled projection step needs a plant without offset (c = 0)"
    return None


def _zoh(A, B, tau):
    from ..benchmarks.arch_linear import zoh

    return zoh(np.asarray(A, float), np.asarray(B, float), tau)


def _aggregate(net_data, lam):
    """Storage functions of Section 6 and their composition (Thm. 4.2)."""
    from ..numerics.certificates import CertificateError
    from .compositional import LinearSubsystem, abstract_subsystem, compose, storage_function

    pairs = []
    for d in net_data["subsystems"]:
        s = LinearSubsystem(d["A"], d["B"], d["C1"], d["C2"], d["D"])
        k = s.n
        one = np.ones((k, 1))
        try:
            a, Q = abstract_subsystem(s, one, H=one, Z=np.eye(k), W_hat=one, B_hat=np.eye(1))
            f = storage_function(
                s,
                a,
                one,
                Mhat=np.eye(k),
                K=-lam * np.eye(k),
                kappa=2 * lam,
                Z=np.eye(k),
                W=np.eye(k),
                W_hat=one,
                H=one,
                X11=np.zeros((k, k)),
                X12=np.eye(k),
                X22=np.zeros((k, k)),
                Q=Q,
            )
        except (ValueError, CertificateError) as exc:
            raise NotApplicable(f"the Section 6 aggregation does not apply: {exc}") from exc
        pairs.append(f)
    try:
        return compose(pairs, np.asarray(net_data["coupling"], float), search="none")
    except (ValueError, CertificateError) as exc:
        raise NotApplicable(f"composition (Thm. 4.2) fails: {exc}") from exc


def _sup_power_norm(G, max_power=100_000):
    """:math:`\\sup_k \\|G^k\\|_2` as :math:`\\max_{j < k_0} \\|G^j\\|_2` for the first
    :math:`k_0` with :math:`\\|G^{k_0}\\|_2 \\le 1` (then :math:`\\|G^{qk_0 + j}\\| \\le
    \\|G^j\\|` [elementary]); None if no such power is found."""
    n = G.shape[0]
    Pk = np.eye(n)
    best = 1.0
    for _ in range(1, max_power + 1):
        Pk = G @ Pk
        nk = float(np.linalg.norm(Pk, 2))
        if nk <= 1.0:
            return best * (1 + 1e-9)
        best = max(best, nk)
    return None


def _group_boxes(box, groups, delta, grow=False):
    """The box of abstract states :math:`z` with :math:`P z + e` in ``box`` for every
    :math:`\\|e\\|_\\infty \\le \\delta` (``grow=False``; lower bounds raised by delta) or the
    box outside of which :math:`Pz + e` misses ``box`` (``grow=True``)."""
    lo = np.asarray(box.lo, float)
    hi = np.asarray(box.hi, float)
    zl, zh, i = [], [], 0
    for k in groups:
        a, b = float(np.max(lo[i : i + k])), float(np.min(hi[i : i + k]))
        if grow:
            zl.append(a - delta)
            zh.append(b + delta)
        else:
            zl.append(a + delta)
            zh.append(b - delta)
        i += k
    return np.array(zl), np.array(zh)


#: theory-register ID of the sampled projection step (new; private note)
PROJECTION_RESULT = "R-0053"


def _contracting_power(G, max_power=100_000):
    """The first :math:`k_0 \\ge 1` with :math:`\\|G^{k_0}\\|_2 \\le 1` (as
    :func:`_sup_power_norm`), or None."""
    Pk = np.eye(G.shape[0])
    for k in range(1, max_power + 1):
        Pk = G @ Pk
        if float(np.linalg.norm(Pk, 2)) <= 1.0:
            return k
    return None


class ProjectionWitness:
    """The relation of the sampled projection step (R-0053):
    :math:`R = \\{(x, z) : z = \\Pi x,\\ \\varphi(x - P z) \\le \\delta\\}` with
    :math:`\\varphi(e) = \\max_{j < k_0} \\|G^j e\\|_2 = \\sup_{j \\ge 0} \\|G^j e\\|_2`
    (:math:`k_0` the first power with :math:`\\|G^{k_0}\\|_2 \\le 1`), so
    :math:`\\varphi(G e) \\le \\varphi(e)` and :math:`\\|e\\|_\\infty \\le \\varphi(e) \\le
    \\beta \\|e\\|_2`. Functional: :meth:`abstract_state` is :math:`\\Pi x` (membership
    also needs the deviation bound, :meth:`contains`)."""

    name = "aggregation_projection"

    def __init__(self, P, Pi, G, delta):
        self.P, self.Pi = np.asarray(P, float), np.asarray(Pi, float)
        self.G = np.asarray(G, float)
        self.delta = float(delta)
        self.k0 = _contracting_power(self.G)
        if self.k0 is None:
            raise ValueError("no power of G has norm at most 1")

    def phi(self, e) -> np.ndarray:
        """:math:`\\varphi(e)` per row of ``e``."""
        e = np.atleast_2d(np.asarray(e, float))
        out = np.linalg.norm(e, axis=1)
        v = e
        for _ in range(1, self.k0):
            v = v @ self.G.T
            out = np.maximum(out, np.linalg.norm(v, axis=1))
        return out

    def abstract_state(self, x_c):
        """:math:`\\Pi x` (rows allowed)."""
        return np.asarray(x_c, float) @ self.Pi.T

    def contains(self, x_c, x_a) -> bool:
        """True when :math:`z = \\Pi x` (to 1e-9 relative) and
        :math:`\\varphi(x - Pz) \\le \\delta`."""
        x = np.atleast_2d(np.asarray(x_c, float))
        z = np.atleast_2d(np.asarray(x_a, float))
        same = np.allclose(z, x @ self.Pi.T, rtol=1e-9, atol=1e-12)
        return bool(same and np.all(self.phi(x - z @ self.P.T) <= self.delta))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "delta": self.delta, "k0": int(self.k0)}


class AggregationInterface:
    """:math:`u = K(x - P z) + \\tilde R \\hat u`: the interface of the sampled projection
    step (R-0053; the form of Zamani and Arcak 2018, Sec. 6, with :math:`Q = 0`)."""

    name = "aggregation_interface"

    def __init__(self, P, K, R):
        self.P, self.K, self.R = (np.asarray(a, float) for a in (P, K, R))

    def concrete_inputs(self, x_c, x_a, u_a):
        """The single input :math:`K(x_c - P x_a) + \\tilde R u_a`."""
        x = np.asarray(x_c, float).reshape(-1)
        z = np.asarray(x_a, float).reshape(-1)
        return self.K @ (x - self.P @ z) + self.R @ np.atleast_1d(np.asarray(u_a, float))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name}


def projection_relation(view, P, Pi, K, R, delta):
    """The relation of the sampled projection step (R-0053): the sampled abstract network
    on the left of a delta-approximate alternating simulation of the entry's sampled linear
    network, witness :class:`ProjectionWitness`, interface :class:`AggregationInterface`,
    outputs (states) within delta in the infinity norm (Tabuada 2009, Def. 9.6)."""
    from ..core.relation.relations import Distance, Precision, Relation

    n = P.shape[0]
    A_d, B_d = np.asarray(view.system.A, float), np.asarray(view.system.B, float)
    G = (np.eye(n) - P @ Pi) @ (A_d + B_d @ K)
    return Relation(
        "alternating_simulation",
        "abstract",
        Distance("inf"),
        precision=Precision(float(delta)),
        witness=ProjectionWitness(P, Pi, G, delta),
        interface=AggregationInterface(P, K, R),
    )


def projection_guarantee(relation) -> Guarantee:
    """The guarantee of the sampled projection step (R-0053, new, reviewed): ``relation``
    (:func:`projection_relation`) holds under the exact sampled linear model and the
    identities (S1)-(S4), which ddma checks only in floating point (an uncertified
    assumption, so the guarantee is conditional). The record's step 1 and the run's result
    share this guarantee."""
    return Guarantee(
        RelationHolds(relation),
        sources=(Citation(ZA18, "Sec. 6, Thm. 4.2 (the aggregation P, K, R)"),),
        results=(PROJECTION_RESULT,),
        assumptions=(
            Assumption(
                "exact_linear_model",
                "the entry is exactly x+ = A_d x + B_d u (E w = 0, c = 0; checked)",
            ),
            Assumption(
                "sampled_identities",
                "A_d P = P A_hat_d, B_d R = P B_hat_d and Pi (A_d + B_d K)(I - P Pi) = 0 hold "
                "exactly, so z = Pi x is exact (R-0053 (S1)-(S3)), and ||G^k0||_2 <= 1 (S4); "
                f"ddma checks (S1)-(S3) in floating point only (relative {SAMPLED_TOL:g}) and "
                "(S4) with floating-point norms; when A_hat_d has eigenvalues of modulus >= 1, "
                "a rounding gap in Pi x - z can grow with the step count (linearly for a "
                "semisimple eigenvalue on the unit circle, faster otherwise)",
                certified=False,
            ),
        ),
        note="sampled projection step of ddma (R-0053, new): under the interface, Pi x follows "
        "the sampled abstract network exactly and phi(x - P Pi x) never increases; outputs x "
        "and P z within delta in the infinity norm; abstract inputs kept only when the lifted "
        "input stays in U for every deviation of size delta; the sampled-data identities "
        "and the contraction are checked in floating point (uncertified assumption); on a "
        "box B of abstract states (the grid's, in the record) the abstract network is "
        "deterministic, an abstract input whose successor leaves B is not enabled and the "
        "others are answered as on R^N, so the relation intersected with R^n x B still holds "
        "[elementary]",
    )


def aggregation_records(view, abst, Ah, Bh, P, Pi, K, R, pts, delta, step=None):
    """The record of ``ddma.compositional.aggregation.reach``: a family of two abstractions.

    1. The sampled projection step (R-0053, new): the sampled abstract network
       :math:`z^+ = \\hat A_d z + \\hat B_d \\hat u` with output :math:`Pz`, abstract
       inputs the kept points, on the left of an approximate alternating simulation of the
       entry's sampled linear network (on :math:`\\mathbb R^n`: its dynamics are linear),
       witness :class:`ProjectionWitness`, interface :class:`AggregationInterface`, outputs
       within :math:`\\delta` in the infinity norm (Tabuada 2009, Def. 9.6 with the
       abstraction on the left).
    2. The grid: the sampled abstract network on the tightened box with the kept input
       points, related to the grid abstraction by the feedback refinement "z in the cell"
       (Reissig et al. 2017, Def. V.2, Thm. VIII.4).

    Both steps share one record of the middle system (the sampled abstract network on the
    grid's box, output :math:`Pz`), so :func:`ddma.core.compose` chains them: the relations
    do not compose into one relation, but the chain rule "alternating simulation, then
    feedback refinement" (R-0054, Theorem B, new, reviewed) transfers controllers of the
    grid for specifications of the outputs :math:`Pz` tightened by :math:`\\delta`. The
    run's reach-avoid controller stops at the target; the rule covers controllers that stop
    since R-0057 (Theorem B', new, reviewed), with the same conclusion as the run's own
    argument (:class:`AggregationReach`), which the run's guarantee still cites.
    Step 1's abstract network is the run's restricted to the grid's box, which keeps the
    relation (an elementary step, stated in the shared guarantee's note)."""
    from ..core import Abstraction, Box, FiniteSet, LinearSystem, Method, restrict

    n, N = P.shape
    Rn = Box(np.full(n, -np.inf), np.full(n, np.inf))
    # the relation compares states: the record's output is the state (C = I). The concrete
    # initial set is R^n, stated explicitly: with the abstraction on the left, every abstract
    # initial state z0 (all of R^N) needs a related concrete one, x0 = P z0 (Def. 9.6,
    # condition 1; R-0053 with X_c0 = R^n); restrict() alone keeps a box X0 of the entry
    concrete = dataclasses.replace(
        restrict(view.system, Rn, allow_larger=True),
        C=np.eye(n), D=None, output_space=Rn, initial=Rn,
    )  # fmt: skip
    U_a = FiniteSet(np.asarray(pts, float))
    # one record of the middle system for both steps (so the two chain, core.compose): the
    # sampled abstract network on the grid's box, output P z
    network = LinearSystem(Ah, Bh, state_space=abst.domain, input_space=U_a, C=P,
                           output_space=Rn, time=view.time,
                           name="abstract network (sampled)")  # fmt: skip
    if step is None:
        rel = projection_relation(view, P, Pi, K, R, delta)
        step = (rel, projection_guarantee(rel))
    rel, g = step
    # the run's projection guarantee is for the abstract network on R^N; on the grid's box,
    # an abstract input is enabled only where the successor stays in the box, and for those
    # inputs the concrete answer is the same, so the relation still holds [elementary]
    step1 = Abstraction(
        concrete, network, rel, (g,),
        Method("ddma.compositional.sampled_projection", (Citation(ZA18, "Sec. 6"),),
               {"delta": float(delta), "abstract_dimension": int(N)}),
    )  # fmt: skip
    step2 = abst.as_abstraction(network)
    return (step1, step2)


class AggregationReach:
    """Certified set and static controller of :func:`_run` (see the module)."""

    def __init__(
        self, ctrl, P, Pi, K, R, beta, delta, abst_guarantee, relation_guarantee, time=None
    ):
        self.ctrl = ctrl
        self.time = time
        self.cells = CellSet(ctrl)
        self.P, self.Pi, self.K, self.R = P, Pi, K, R
        self.beta, self.delta = float(beta), float(delta)
        self._abst = abst_guarantee
        self._rel = relation_guarantee

    def deviation(self, x):
        """:math:`\\beta \\|x - P\\Pi x\\|_2` per row: the bound on every later deviation."""
        x = np.atleast_2d(np.asarray(x, float))
        e = x - (x @ self.Pi.T) @ self.P.T
        return self.beta * np.linalg.norm(e, axis=1)

    def contains(self, x):
        """Rows certified: small enough deviation and :math:`\\Pi x` winning."""
        x = np.atleast_2d(np.asarray(x, float))
        ok = self.deviation(x) <= self.delta
        if ok.any():
            ok[ok] = self.cells.contains(x[ok] @ self.Pi.T)
        return ok

    def safe_input(self, x):
        """:math:`K(x - P\\Pi x) + \\tilde R\\,\\hat u(\\Pi x)`, or None where
        :math:`\\Pi x` is not winning. The deviation is checked only at the start
        (:meth:`contains`): later deviations obey :math:`\\|e_k\\| \\le \\beta\\|e_0\\|`
        but :math:`\\beta\\|e_k\\|` may exceed :math:`\\delta` when :math:`\\beta > 1`."""
        x = np.asarray(x, float).ravel()
        z = self.Pi @ x
        if not self.cells.contains(z[None, :])[0]:
            return None
        v = self.ctrl(z)
        if v is None:
            return None
        return self.K @ (x - self.P @ z) + self.R @ np.atleast_1d(v)

    def steps_bound(self, x):
        """Proven worst-case number of steps to the target from each certified row of
        ``x`` (``inf`` elsewhere): the abstract controller's bound at :math:`\\Pi x`, since
        :math:`\\Pi x` runs the sampled abstract network exactly and a state whose
        :math:`\\Pi x` is in a target cell of the tightened specification is in the
        target (same conditions as :attr:`guarantee`)."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.full(len(x), np.inf)
        ok = self.contains(x)
        if ok.any():
            out[ok] = self.cells.steps_bound(x[ok] @ self.Pi.T)
        return out

    @property
    def guarantee(self) -> Guarantee:
        """Reach-avoid from every certified state: the abstract game on the grid
        (Tabuada 2009, Thm. 6.10; Reissig et al. 2017, Thm. VI.3) for the abstract state
        :math:`\\Pi x`, which runs the sampled abstract network exactly by the sampled
        projection step (R-0053, new; its identities checked in floating point only), and
        the deviation bound (module docstring). New, unproven and conditional."""
        return Guarantee(
            SpecificationSatisfied("reach_avoid"),
            sources=(REACH_SOURCE, REFINE_SOURCE, Citation(ZA18, "Sec. 6, Thm. 4.2")),
            # the grid's feedback refinement and the sampled projection step (R-0053, new,
            # with floating-point checks): the result is new, unproven and conditional (F-94)
            depends_on=(self._abst, self._rel),
            note=(
                "sampled-data argument of ddma.methods.compositional_recipe (R-0053, new; "
                "identities checked in floating point only): the "
                "abstract state Pi x follows the sampled abstract network and the "
                f"deviation stays below delta = {self.delta:g}; specification tightened by "
                "delta"
            ),
            time_scope=sampled_scope(self.time, getattr(self.ctrl, "abstraction", None)),
        )


@register(
    "ddma.compositional.aggregation.reach",
    scope=Scope(time=("discrete",), disturbance="none"),
    # 2: the result rests on the projection step (new, conditional; F-94); 3: the declared
    # network is checked against the entry, the record chains (FP-6); no number changes
    version="3",
    task="reach_avoid",
    applies=_applies,
    sources=(
        Citation(ZA18, "Sec. 6, Thm. 4.2, Thm. 5.5"),
        FRR_SOURCE,
        REACH_SOURCE,
        REFINE_SOURCE,
    ),
    parameters={
        "lambda": "options['interface_gain'] (default 1): K_i = -lambda I, kappa_i = 2 lambda",
        "deviation": "options['deviation'] (default 0.1): bound on |x - P Pi x|_inf",
        "cells": "options['cells_abstract'] (default 49: cells of width 0.2 on the tightened "
        "state set of the entry, aligned with its tightened target and obstacles) per "
        "abstract axis",
        "inputs": "options['input_cells_abstract'] (default 3) points per abstract input axis "
        "in [-b, b], b the network's abstract_input_bound (else the smallest bound of U)",
    },
    description="Zamani-Arcak 2018 compositional aggregation: each group of states is "
    "aggregated into one abstract state (storage functions of Sec. 6, composition by the "
    "dissipativity condition (4.1)-(4.2)); reach-avoid on a grid of the low-dimensional "
    "abstract network, refined through the interface (ddma's sampled projection step, R-0053, new)",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "composition",
                "O(N (n_i)^3 + q^3)",
                None,
                "derived: N subsystem checks, one "
                "eigenvalue problem of (4.1) of size q (internal outputs)",
            ),
            ComplexityStep(
                "abstraction",
                "O(K^N P N)",
                None,
                "derived: K cells per abstract axis, P input points, one successor each",
            ),
            ComplexityStep("synthesis", "O(K^N P)", None, "derived: reach-avoid fixed point"),
        )
    ),
)
def _run(view, ctx):
    from ..synthesis.controllers import reach_avoid
    from .symbolic import LipschitzGrowthBound, build_abstraction, lipschitz_matrix

    opts = ctx.budget.options
    lam = float(opts.get("interface_gain", 1.0))
    delta = float(opts.get("deviation", 0.1))
    cells = int(opts.get("cells_abstract", 49))
    n_in = int(opts.get("input_cells_abstract", 3))
    k = knowledge(view)
    net_data = k.network
    groups = [int(g) for g in net_data["groups"]]
    net = _aggregate(net_data, lam)
    P, R, K = net.interface.P, net.interface.R, net.interface.K
    if np.any(net.interface.Q):
        raise NotApplicable("the sampled argument needs Q = 0")
    if not np.all(np.sum(P != 0, axis=1) == 1) or not np.allclose(P[P != 0], 1.0):
        raise NotApplicable("the tightening needs an aggregation map (one 1 per row of P)")
    tau = float(view.time.period)
    Ad, Bd = np.asarray(view.system.A, float), np.asarray(view.system.B, float)
    Ah, Bh = _zoh(net.abstract.A, net.abstract.B, tau)
    Pi = np.linalg.solve(P.T @ P, P.T)
    n = Ad.shape[0]
    Iproj = np.eye(n) - P @ Pi
    checks = {
        "A_d P = P A_hat_d": np.linalg.norm(Ad @ P - P @ Ah) / max(np.linalg.norm(Ad @ P), 1e-300),
        "B_d R = P B_hat_d": np.linalg.norm(Bd @ R - P @ Bh) / max(np.linalg.norm(P @ Bh), 1e-300),
        "Pi (A_d + B_d K)(I - P Pi) = 0": np.linalg.norm(Pi @ (Ad + Bd @ K) @ Iproj)
        / max(np.linalg.norm(Ad + Bd @ K), 1e-300),
    }
    bad = {c: v for c, v in checks.items() if v > SAMPLED_TOL}
    if bad:
        raise NotApplicable(f"the sampled-data identities fail: {bad}")
    beta = _sup_power_norm(Iproj @ (Ad + Bd @ K))
    if beta is None:
        raise NotApplicable("the deviation dynamics are not contracting in any power")
    X, U = view.sets["X"], view.sets["U"]
    zl, zh = _group_boxes(X, groups, delta)
    if np.any(zl >= zh) or not np.all(np.isfinite(zl)) or not np.all(np.isfinite(zh)):
        raise NotApplicable("the tightened state set is empty or unbounded")
    Xz = Box(zl, zh)
    tl, th = _group_boxes(view.spec.sets["target"], groups, delta)
    Tz = Box(tl, th)
    Oz = [Box(*_group_boxes(o, groups, delta, grow=True))
          for o in _avoid_boxes(view.spec.sets.get("avoid"))]  # fmt: skip
    b = net_data.get("abstract_input_bound")
    b = float(np.min(np.minimum(-U.lo, U.hi))) if b is None else float(b)
    axes = [np.linspace(-b, b, n_in)] * len(groups)
    pts = np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(groups), -1).T
    margin = np.abs(K).sum(axis=1) * delta  # |K e|_inf per coordinate for |e|_inf <= delta
    lifted = pts @ R.T
    keep = np.all((lifted >= U.lo + margin) & (lifted <= U.hi - margin), axis=1)
    if not keep.any():
        raise NotApplicable("no abstract input point keeps the concrete input in U")
    pts = pts[keep]

    def step(z, v, w):
        return z @ Ah.T + v @ Bh.T

    L = lipschitz_matrix(net.abstract.A, net.abstract.A)
    beta_g = LipschitzGrowthBound(L, tau, origin="abstract network matrix (exact)")
    abst = build_abstraction(step, Xz, pts, [cells] * len(groups), beta_g)
    avoid = _cells_meeting(abst, Oz)
    target = _cells_inside(abst, Tz) & ~avoid
    ctrl = reach_avoid(abst, target, avoid)
    rel = projection_relation(view, P, Pi, K, R, delta)
    step = (rel, projection_guarantee(rel))  # shared by the result and the record
    res = AggregationReach(ctrl, P, Pi, K, R, beta, delta, abst.guarantee, step[1], view.time)
    metrics = {
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
        "abstract_dimension": len(groups),
        "deviation_gain": beta,
    }
    notes = (
        f"abstract network of dimension {len(groups)} (coupling from (4.2)), (4.1) margin "
        f"{net.margin:.1e}; deviation gain beta = {beta:.4g}, delta = {delta:g}; "
        f"{int(keep.sum())} of {keep.size} abstract input points kept",
    )
    # the result rests on the sampled projection step (Pi x follows the sampled abstract
    # network, the deviation stays below delta; R-0053) and the grid on that network
    # (feedback refinement): two records that share the middle system (they chain by
    # R-0054 Theorem B, with controllers that stop R-0057; the run's own argument is above)

    def rec():
        return aggregation_records(view, abst, Ah, Bh, P, Pi, K, R, pts, delta, step)

    return Outcome(
        _summary(res.guarantee), res, metrics, "winning abstract cells", notes, record=rec
    )
