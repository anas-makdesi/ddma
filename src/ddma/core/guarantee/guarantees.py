"""Guarantees: what a result is worth, its assumptions and where it is proven (roadmap M1.1).

A :class:`Guarantee` is one claim, the assumptions it rests on, a confidence level and the
sources that prove it. It attaches to any result (a learned model, an abstraction, a
controller, an invariant set), so a result that states no system relation still says what
it is worth. The record design is new (core interface spec, 6 Dec 2026).

Three numbers are kept apart (Concepts page, notation table):

- :math:`\\delta`, the probability error of a stochastic relation, lives in
  :class:`~ddma.core.Precision`, never here;
- :math:`1 - \\beta`, the confidence over the draw of the data, is
  :attr:`Guarantee.confidence` and :attr:`Assumption.confidence`;
- the violation level of an estimated assumption (the probability mass on which it may
  still fail under the sampling law) is :math:`\\zeta`, :attr:`Assumption.violation`
  (Concepts page, notation table; the scenario literature writes :math:`\\varepsilon`,
  which ddma keeps for the precision of a relation).

Theory register. ``results`` on a guarantee or an assumption lists the IDs of the
theory register (``docs/theory/index.md``, ``R-0001``, ...) that the claim rests on. A new
result there makes the guarantee ``"new_unproven"`` (tests check every guarantee ddma builds
against the register).

Combination rule. :meth:`Guarantee.overall_confidence` applies the union bound (Boole's
inequality, as used in Kazemi et al. 2024, Cor. 1): the probabilities :math:`\\beta_i` of
failure of every step and every certified assumption in the chain add up. When an
assumption in the chain is not certified (estimated with no formal bound), no number is
returned: :meth:`Guarantee.conditional` is then True.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "Citation",
    "Assumption",
    "Claim",
    "ModelContainment",
    "RelationHolds",
    "ChainTransfer",
    "SpecificationSatisfied",
    "SatisfiedForSteps",
    "NeverBlocked",
    "SatisfiedWithPromises",
    "JointGoalKept",
    "SatisfiedForMostStates",
    "SatisfiedOnNewRun",
    "SettlesAt",
    "SettlesIn",
    "NoController",
    "ControlledInvariance",
    "ClosedLoopSimulated",
    "ReachSetInclusion",
    "ValueBounds",
    "SatisfiedWithProbability",
    "ProbabilityError",
    "ExpectedCost",
    "CostBound",
    "ErrorBound",
    "PairInequality",
    "ConstantsContained",
    "Guarantee",
    "STATUSES",
    "RESULT_ID",
    "NEW_RESULTS",
]

#: allowed values of :attr:`Guarantee.status`
STATUSES = ("published", "new_unproven")

#: the new (unpublished) results of the theory register, ``docs/theory/index.md``; a
#: guarantee or assumption that cites one makes the guarantee ``"new_unproven"`` (kept equal
#: to the register by ``tests/test_theory_register.py``)
NEW_RESULTS = frozenset(
    {
        "R-0010", "R-0011", "R-0012", "R-0013", "R-0014", "R-0017", "R-0018", "R-0020",
        "R-0021", "R-0022", "R-0025", "R-0027", "R-0028", "R-0029", "R-0030", "R-0031",
        "R-0032", "R-0033", "R-0034", "R-0035",
        "R-0036",
        "R-0037",
        "R-0038",
        "R-0049",
        "R-0050",
        "R-0051",
        "R-0052",
        "R-0053",
        "R-0054",
        "R-0056",
        "R-0057",
        "R-0058",
        "R-0060",
        "R-0061",
        "R-0062",
        "R-0065",
        "R-0068",
        "R-0074",
        "R-0077",
        "R-0080",
        "R-0083",
        "R-0146",
        "R-0176",
        "R-0177",
        "R-0180",
        "R-0181",
        "R-0230",
        "R-0236",
        "R-0237",
        "R-0238",
        "R-0242",
        "R-0243",
        "R-0244",
        "R-0248",
        "R-0257",
        "R-0263",
        "R-0388",
        "R-0389",
        "R-0275",
        "R-0276",
        "R-0281",
        "R-0282",
        "R-0283",
        "R-0312",
        "R-0313",
        "R-0317",
        "R-0320",
        "R-0323",
        "R-0326",
        "R-0327",
        "R-0340",
        "R-0358",
        "R-0400",
    }
)  # fmt: skip

#: form of a theory-register ID (``docs/theory/index.md``), e.g. ``"R-0002"``
RESULT_ID = re.compile(r"R-\d{4}")


def _results(values) -> tuple:
    """``values`` as a tuple of theory-register IDs (raises on another form)."""
    if isinstance(values, str):
        values = (values,)
    out = tuple(values)
    for v in out:
        if not isinstance(v, str) or not RESULT_ID.fullmatch(v):
            raise ValueError(f"results must be theory-register IDs like 'R-0002', not {v!r}")
    return out


#: the union-bound rule, as cited by :meth:`Guarantee.overall_confidence`
UNION_BOUND_SOURCE = ("kazemi2024datadriven", "Cor. 1 (arXiv 2206.08069; union bound)")


def _plain(v: Any) -> Any:
    """Numbers, strings, lists and dicts only (for ``to_dict``)."""
    if hasattr(v, "to_dict"):
        return v.to_dict()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return type(v).__name__


@dataclass(frozen=True)
class Citation:
    """Where something is proven: a key of ``docs/references.bib`` and the place in it."""

    key: str
    location: str = ""

    def __str__(self) -> str:
        return f"{self.key}, {self.location}" if self.location else self.key

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"key": self.key, "location": self.location}


@dataclass(frozen=True, eq=False)
class Assumption:
    """One assumption a guarantee rests on.

    - ``name``: short identifier, e.g. ``"monotone"``, ``"jacobian_bounds"``,
      ``"disturbance_bounds"``, ``"growth_inequality"``, ``"environment"``.
    - ``statement``: the statement in the symbols of the notation table.
    - ``origin``: ``"given"`` (stated by the user) or ``"estimated"`` (from data).
    - ``parameters``: the numbers it fixes (signs, Jacobian bounds, w_lo, w_hi, ...).
    - ``certified``: False when it is not known to hold (estimated with no formal bound, or
      an environment assumption that ddma does not check); a guarantee that rests on it is
      then *conditional*.
    - ``confidence``: :math:`1 - \\beta` of an estimate with a sampling guarantee.
    - ``violation``: the violation level :math:`\\zeta`, the probability mass on which an
      estimate may still fail.
    - ``source``: where the assumption or its estimate is justified.
    - ``results``: theory-register IDs the estimate rests on (e.g. ``("R-0008",)``).
    - ``frame``: the coordinate frame the statement is made in (a
      :class:`~ddma.core.Frame`; None: the system's own coordinates).
    - ``order``: the order cone a monotonicity statement refers to (a
      :class:`~ddma.core.OrderCone`; None: the standard componentwise order for an
      assumption that states a monotonicity, otherwise no order).
      Requirement 4 of the cones study (10 Dec 2026): an assumption names its frame and
      order, because a Jacobian bound or a monotonicity holds in one frame and for one cone.
    """

    name: str
    statement: str = ""
    origin: str = "given"
    parameters: Mapping = field(default_factory=dict)
    certified: bool = True
    confidence: float = 1.0
    violation: float = 0.0
    source: Citation | None = None
    results: tuple = ()
    frame: Any = None
    order: Any = None

    def __post_init__(self):
        object.__setattr__(self, "results", _results(self.results))
        if self.origin not in ("given", "estimated"):
            raise ValueError("origin must be 'given' or 'estimated'")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must lie in [0, 1]")
        if not 0.0 <= self.violation <= 1.0:
            raise ValueError("violation must lie in [0, 1]")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "assumption",
            "name": self.name,
            "statement": self.statement,
            "origin": self.origin,
            "parameters": _plain(dict(self.parameters)),
            "certified": bool(self.certified),
            "confidence": float(self.confidence),
            "violation": float(self.violation),
            "source": None if self.source is None else self.source.to_dict(),
            "results": list(self.results),
            **({} if self.frame is None else {"frame": self.frame.to_dict()}),
            **({} if self.order is None else {"order": self.order.to_dict()}),
        }


@runtime_checkable
class Claim(Protocol):
    """What a guarantee asserts: any record with a ``kind`` string (an open set)."""

    kind: str


def _claim_dict(claim) -> dict:
    out = {"type": "claim", "kind": claim.kind}
    for k, v in vars(claim).items():
        if k != "kind":
            out[k] = _plain(v)
    return out


@dataclass(frozen=True, eq=False)
class ModelContainment:
    """:math:`F(z) \\subseteq S(z)` for every :math:`z`, for every system that satisfies the
    assumptions and could have produced the data (simulating maps: TAC 2024, Def. 3, 4), or,
    for a model built from the known map (model track, e.g. the Jacobian-bound image of
    thesis Sec. 3.1.2), for that map under the assumptions."""

    kind: str = field(default="model_containment", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class RelationHolds:
    """The relation of an abstraction holds between its concrete and abstract systems."""

    relation: Any
    kind: str = field(default="relation_holds", init=False)

    def to_dict(self) -> dict:
        """Plain-data form; the relation is given by its kind and direction."""
        r = self.relation
        return {"type": "claim", "kind": self.kind, "relation": r.kind, "left": r.left}


@dataclass(frozen=True, eq=False)
class ChainTransfer:
    """Along a chain of two steps whose relations do not compose into one relation, what
    ``transfers`` from the abstract system of the outer step to the concrete system of the
    inner step (for example ``("control",)``: an abstract controller refines to a concrete
    one), under ``conditions``, by the chain rule ``rule``
    (:func:`ddma.core.chain_rules`). ``tightening`` is the sum of the steps' scalar
    precisions, by which the specification must be tightened (0.0 for exact steps; None when a
    precision is not a scalar, then read the steps; a simulation function's
    :math:`\\max(v_0, \\gamma(\\nu))` is its precision)."""

    rule: str
    transfers: tuple
    conditions: str = ""
    tightening: float | None = None
    kind: str = field(default="chain_transfer", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


#: "Reached and known": a goal of its own for controllers that do not see the exact state at once.
#: **Reached** (``"reach_avoid"``) means that the system *was* in the target, in every method.
#: **Reached and known** means that, moreover, the controller names an instant at which the system
#: was in the target. With a thermometer that shows 19.9 and may be wrong by 0.3, a room of 20.1
#: degrees has reached "at least 20", but the controller cannot know it (R-0303).
REACHED_AND_KNOWN = "reach_avoid_known"

#: goals that follow from a goal with another name
_ALSO = {REACHED_AND_KNOWN: ("reach_avoid",)}


@dataclass(frozen=True, eq=False)
class SpecificationSatisfied:
    """The closed loop of the concrete system with the refined controller satisfies the
    specification (``"safety"``, ``"reach_avoid"``, ...), from every state of the
    controller's domain. For a safe envelope (a controlled invariant set with a map of
    certified inputs, :class:`ddma.MonotoneEnvelope`, :class:`ddma.BoxEnvelope`) the
    controller is that map and its domain the envelope: every safety result has this one
    claim (maintainer's decision, 2026-12-07)."""

    specification: str
    kind: str = field(default="specification_satisfied", init=False)

    def proves(self, goal: str) -> bool:
        """Whether the claim includes the goal of this name: its own, or one that follows from
        it. "Reached and known" (:data:`REACHED_AND_KNOWN`) includes "reached", not the other
        way round."""
        return goal == self.specification or goal in _ALSO.get(self.specification, ())

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class SatisfiedForSteps:
    """Every run of the closed loop from the states the result names satisfies ``specification``
    during its first ``steps`` steps. Nothing is said about later steps (R-0346)."""

    specification: str
    steps: int
    kind: str = field(default="satisfied_for_steps", init=False)

    def __post_init__(self):
        if not self.steps >= 0:
            raise ValueError("steps must be >= 0")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class SatisfiedWithPromises:
    """From the states the result names (R-0355): the closed loop of ``player`` satisfies
    ``specification`` if every player in ``promised_by`` keeps its promise, and each of them **can**
    keep it by itself, whatever all the others do, as long as every player stays within its
    ``limits`` (player -> ``(lowest, highest)`` inputs). Nothing is said about whether they want to.
    """

    specification: str
    player: str
    promised_by: tuple
    limits: Mapping = field(default_factory=dict)
    kind: str = field(default="satisfied_with_promises", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class NeverBlocked:
    """From the states the result names (R-0400): the closed loop of ``player`` satisfies
    ``specification`` if the players in ``promised_by`` keep their promises. At every step of every
    run in which no promise is broken for good yet, all others **together** still have a way to
    keep all of these promises, although ``player`` goes on with its controller and whatever the
    disturbance does. All players stay within their ``limits`` (player -> ``(lowest, highest)``
    inputs). Nothing is said about whether the others want to keep their promises."""

    specification: str
    player: str
    promised_by: tuple
    limits: Mapping = field(default_factory=dict)
    kind: str = field(default="never_blocked", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class JointGoalKept:
    """Every run of the network whose external signals keep ``inputs`` and ``disturbances`` meets
    ``goal``, a goal about the signals of several ``parts`` together, because every part keeps its
    promise and the promises imply the goal (R-0379). A run that stops because its outside can't go
    on has not lost the goal. With random parts: with probability at least
    ``probability``, up to step ``horizon`` (None: for ever)."""

    goal: str
    parts: tuple
    inputs: Any = None
    disturbances: Any = None
    probability: float | None = None
    horizon: int | None = None
    kind: str = field(default="joint_goal_kept", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class SettlesIn:
    """Every run of the closed loop from the states the result names is in the target set at step
    ``steps`` and at every later one ("eventually always", in temporal logic :math:`F\\,G`).
    ``level``: the level of the certificate function that is not crossed again (R-0295)."""

    steps: int
    level: float
    kind: str = field(default="settles_in", init=False)

    def __post_init__(self):
        if not self.steps >= 0:
            raise ValueError("steps must be >= 0")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class SettlesAt:
    """Every run of the closed loop from the states the result names comes closer and closer to
    ``point``, and runs that start near it stay near it (asymptotic stability). From step ``steps``
    on, :math:`V(x_k) \\le \\kappa^{k - \\text{steps}} \\ell` with ``kappa`` :math:`< 1` and
    ``level`` :math:`\\ell`, for a certificate function :math:`V` that is 0 only at ``point``
    (R-0328). ``stable`` is False when another controller acts in the first ``steps`` steps: then
    the runs come to ``point`` all the same, but one that starts near it may first be moved
    away."""

    point: tuple
    kappa: float
    level: float
    steps: int = 0
    stable: bool = True
    kind: str = field(default="settles_at", init=False)

    def __post_init__(self):
        object.__setattr__(self, "point", tuple(float(a) for a in self.point))
        if not 0 <= self.kappa < 1:
            raise ValueError("kappa must lie in [0, 1)")
        if not (self.steps >= 0 and self.level >= 0):
            raise ValueError("steps and level must be >= 0")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class SatisfiedForMostStates:
    """The closed loop of a **deterministic** concrete system with a refined controller
    satisfies the specification within ``steps`` moves (up to the precision of the relation)
    with probability at least ``probability`` over the state, not from every state of the
    controller's domain (R-0097, :mod:`ddma.core.relation.coverage`). ``law`` is the law of a state
    inside its cell. ``reading`` says which state is random:

    - ``"drawn_start"``: the first state only; the moves lie within what the relation covers;
    - ``"density"``: the first state, with an assumed bound on the density of the later ones;
    - ``"redrawn"``: the state is drawn again in its cell before every move (Devonport et al.
      2021, Thm. 1), which is not a run of the system."""

    specification: str
    probability: float
    steps: int
    reading: str = "drawn_start"
    law: Any = "uniform on each cell"
    kind: str = field(default="satisfied_for_most_states", init=False)

    def __post_init__(self):
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must lie in [0, 1]")
        if self.reading not in ("drawn_start", "density", "redrawn"):
            raise ValueError("reading must be 'drawn_start', 'density' or 'redrawn'")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class SatisfiedOnNewRun:
    """**One** new run, drawn like the recorded ones, satisfies ``specification`` within ``steps``
    steps with probability at least ``probability`` (R-0322). The probability is over the first
    state (and the noise) of that run; the confidence of the guarantee is over the recorded runs.
    Nothing is said about a given first state, another law of the first state, or later steps."""

    specification: str
    probability: float
    steps: int
    kind: str = field(default="satisfied_on_new_run", init=False)

    def __post_init__(self):
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must lie in [0, 1]")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class NoController:
    """No controller of the concrete system satisfies the specification (``"safety"``,
    ``"reach_avoid"``, ...) from any state of the set the result names: the negative
    answer. It transfers from an abstraction whose relation transfers ``"negative"`` (the
    concrete system on the left of an exact alternating simulation: Tabuada 2009, Prop. 8.7
    with the roles swapped, Prop. 6.3 and the paragraph after Prop. 8.7; for the
    order-based lower abstraction of Saoud et al. 2026 the text after their Thm. 2), when
    the abstraction has no controller from the related abstract states. The claim is
    relative to the concrete transition system as modelled (its input set, period or held
    steps) and to state-feedback controllers as in Tabuada 2009, Ch. 6; ``conditions``
    states these and the relation kind's ``transfer_conditions`` (e.g. only controllers
    whose inputs lie in the abstraction's input set). Core requirement 9 (CR-8)."""

    specification: str
    conditions: str = ""
    kind: str = field(default="no_controller", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ControlledInvariance:
    """The set is controlled invariant for the concrete system (robustly, for every
    disturbance in its support) and lies in the safe set it was computed for.

    Not used by ddma's own results: one claim key, ``SpecificationSatisfied("safety")``,
    covers every safety result, controlled invariance being one way to satisfy a safety
    specification (decision of the maintainer, 2026-12-07). Kept so that existing records
    and user code still load."""

    kind: str = field(default="controlled_invariance", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ClosedLoopSimulated:
    """The closed loop of the concrete system with a refined controller, started from a
    related pair of initial states, is simulated by the closed loop of the abstract system
    with the abstract controller (Tabuada 2009, Prop. 6.3, Prop. 8.7 and Sec. 8.2). So every
    output behaviour of the first is one of the second (Prop. 4.9) and a specification on
    behaviours that the abstract closed loop meets transfers; for maximal behaviours the
    abstract closed loop must also be non-blocking on its reachable states."""

    kind: str = field(default="closed_loop_simulated", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ReachSetInclusion:
    """The computed sets contain the reachable sets up to ``horizon`` (e.g. Alanwar et al.
    2023); a result with no system relation."""

    horizon: int | None = None
    kind: str = field(default="reach_set_inclusion", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ValueBounds:
    """Lower and upper bounds on the probability of satisfying ``specification`` within
    ``horizon``, per abstract state (e.g. Skovbekk et al. 2025). ``conditions``: for which
    controllers the upper bound holds, when that is not every controller."""

    specification: str = ""
    horizon: int | None = None
    conditions: str = ""
    kind: str = field(default="value_bounds", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class SatisfiedWithProbability:
    """From every initial state the result names, the closed loop satisfies ``specification``
    within ``horizon`` steps with probability at least ``probability`` over the noise of the
    system, whatever the disturbance does. The probability is about the system; the confidence
    of the guarantee is about data."""

    specification: str = ""
    probability: float = 1.0
    horizon: int | None = None
    kind: str = field(default="satisfied_with_probability", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ProbabilityError:
    """The probability of ``specification`` within ``horizon`` steps, computed on a finite
    chain, differs by at most ``value`` from that of the system, from every state of the
    domain (e.g. `soudjani2013adaptive`, Thm. 3.2)."""

    specification: str = ""
    horizon: int | None = None
    value: float = 0.0
    kind: str = field(default="probability_error", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ExpectedCost:
    """Lower and upper bounds on the expected total cost of a run of a random system for the cost
    problem ``problem``, per abstract state: the controller costs at most the upper one on average,
    and no controller costs less than the lower one. ``horizon``: the number of steps, None
    without a time limit. ``conditions``: when a run ends, and for which controllers the lower bound
    holds."""

    problem: str = ""
    horizon: int | None = None
    conditions: str = ""
    kind: str = field(default="expected_cost", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class CostBound:
    """Every closed-loop run from a state :math:`x_0` of the domain stops, and its cost for
    the problem ``problem`` (:class:`~ddma.core.CostProblem`: running cost plus terminal
    cost at the stopping state, worst case over disturbances) is at most the bound the
    result gives for :math:`x_0` (``side = "upper"``; `reissig2019symbolic`, Thm. V.6,
    VI.4). ``side = "lower"`` is kept for bounds no controller can beat (Mazo and Tabuada
    2011), not built yet."""

    problem: str = ""
    side: str = "upper"
    kind: str = field(default="cost_bound", init=False)

    def __post_init__(self):
        if self.side not in ("upper", "lower"):
            raise ValueError("side must be 'upper' or 'lower'")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ErrorBound:
    """A bound ``value`` on the distance (``metric``) between the outputs of two systems."""

    metric: str = ""
    value: Any = None
    kind: str = field(default="error_bound", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class PairInequality:
    """Bounds estimated from data hold for a *fresh* pair of samples, with a probability.

    A pair :math:`(z, r), (z', r')` of independent samples drawn from the law of the data
    satisfies ``inequality`` with probability at least :math:`1 - \\zeta`, where
    :math:`\\zeta` is ``violation`` (all outputs together); the confidence
    :math:`1 - \\beta` over the draw of the data is :attr:`Guarantee.confidence`. It is a
    statement about a random pair, never that the bounds hold at every point (no finite
    data set gives that). ``inequality``: ``"growth"`` (TAC 2024, Eq. (31): componentwise
    :math:`r_i - r'_i \\le \\bar a_i [z - z']^+ + \\underline a_i [z - z']^- + 2 w_i`) or
    ``"lipschitz"`` (:math:`|r_i - r'_i| \\le 2 w_i + L_i |z - z'|_\\infty`).
    ``parameters``: the bounds (Jacobian bounds, w, L) and any condition on the fresh pair
    (``"condition"``, e.g. ``"z != z'"``). Examples: TAC 2024, Prop. 9
    (theory register R-0008); the largest-slope estimate (R-0039)."""

    inequality: str = "growth"
    violation: float = 1.0
    parameters: Mapping = field(default_factory=dict)
    kind: str = field(default="pair_inequality", init=False)

    def __post_init__(self):
        if not 0.0 <= self.violation <= 1.0:
            raise ValueError("violation must lie in [0, 1]")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class ConstantsContained:
    """The true value of the unknown constants :math:`\\lambda` lies in ``where`` (a set),
    for example the values consistent with the data (CR-4,
    :func:`ddma.core.consistent_constants`)."""

    where: Any = None
    kind: str = field(default="constants_contained", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        w = self.where
        return {"kind": self.kind, "where": w.to_dict() if hasattr(w, "to_dict") else None}


def _unique(items):
    """Items in order, without repeats of the same object (identity)."""
    seen, out = set(), []
    for it in items:
        if id(it) not in seen:
            seen.add(id(it))
            out.append(it)
    return out


@dataclass(frozen=True, eq=False)
class Guarantee:
    """One claim, its assumptions, its confidence and its sources.

    - ``claim``: what is asserted (:class:`ModelContainment`, :class:`RelationHolds`, ...).
    - ``assumptions``: the assumptions of *this* step; those of earlier steps are reached
      through ``depends_on`` (see :meth:`all_assumptions`).
    - ``confidence``: :math:`1 - \\beta` of this step given its assumptions (1.0:
      deterministic).
    - ``sources``: where the claim is proven.
    - ``status``: ``"published"`` or ``"new_unproven"``; defaults to ``"new_unproven"``
      when ``sources`` is empty, when it or one of its assumptions cites a new result of
      the theory register (:data:`NEW_RESULTS`), or when any guarantee it depends on (at
      any depth) is ``"new_unproven"``: a result is only as proven as its weakest step. Asking for
      ``"published"`` over an unproven dependency raises.
    - ``depends_on``: the guarantees this one is built on (never dropped when results are
      combined).
    - ``note``: free text, e.g. why a statement is marked new.
    - ``results``: the theory-register IDs (``docs/theory/index.md``) the claim rests on,
      e.g. ``("R-0002",)``; a new result there is cited as "new, unproven (R-00xx)" and its
      proof is not public.
    - ``time_scope``: where in time the claim holds (a :class:`~ddma.core.TimeScope`), e.g.
      "at sampling instants, period :math:`\\tau`" for a result on a sampled
      continuous-time system; None: not stated on the guarantee (an
      :class:`~ddma.core.Abstraction` then reports the scope of its concrete system,
      :attr:`~ddma.core.Abstraction.time_scope`). Sampling link, core change 5.
    - ``data``: the data this step rests on and how it responds to more data (a
      :class:`~ddma.core.DataBasis`, CR-11), or None when the step rests on no recorded
      data; :func:`~ddma.core.after_update` reads it.
    - ``dates``: the dates for which this step holds (a :class:`~ddma.core.ValidDates`), for a
      system that changes while it runs; None: no end. A result built on it ends with it: read
      :meth:`valid_dates` of the result, which looks at the whole chain.
    - ``own_dates``: True when this step itself shows for which dates the results below it can be
      used: its ``dates`` then replace theirs. Either it proves how long they go on holding
      (:func:`~ddma.core.with_end_date`), or it uses them one after the other, each only at a
      date for which it holds (a plan with another model per step).

    Assumptions and guarantees shared along a chain are counted once (by identity) by
    :meth:`all_assumptions` and :meth:`overall_confidence`.
    """

    claim: Any
    assumptions: tuple = ()
    confidence: float = 1.0
    sources: tuple = ()
    status: str | None = None
    depends_on: tuple = ()
    note: str = ""
    results: tuple = ()
    time_scope: Any = None
    constant_scope: Any = None
    data: Any = None
    dates: Any = None
    own_dates: bool = False

    def __post_init__(self):
        if self.own_dates and self.dates is None:
            raise ValueError("own_dates needs dates")
        object.__setattr__(self, "results", _results(self.results))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        weak = any(g.status == "new_unproven" for d in self.depends_on for g in d.chain())
        cited = set(self.results).union(*(a.results for a in self.assumptions))
        weak = weak or bool(cited & NEW_RESULTS)
        if self.status is None:
            proven = bool(self.sources) and not weak
            object.__setattr__(self, "status", "published" if proven else "new_unproven")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if self.status == "published" and not self.sources:
            raise ValueError("a published guarantee needs at least one source")
        if self.status == "published" and weak:
            raise ValueError(
                "a guarantee that rests on an unproven one or on a new result cannot be published"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must lie in [0, 1]")
        if not isinstance(self.claim, Claim):
            raise TypeError("claim must be a record with a 'kind' string")

    def chain(self) -> tuple:
        """This guarantee and every guarantee it depends on, each once (depth first)."""
        out = [self]
        for g in self.depends_on:
            out.extend(g.chain())
        return tuple(_unique(out))

    def all_assumptions(self) -> tuple:
        """Every assumption in the chain, each once."""
        return tuple(_unique(a for g in self.chain() for a in g.assumptions))

    def conditional(self) -> bool:
        """True if any assumption in the chain is not certified."""
        return any(not a.certified for a in self.all_assumptions())

    def overall_confidence(self) -> float | None:
        """Confidence of the whole chain by the union bound, or None when conditional.

        :math:`1 - \\sum_i \\beta_i` over every guarantee of the chain and every assumption
        in it (each counted once), floored at 0 (Boole's inequality; Kazemi et al. 2024,
        Cor. 1 uses it the same way).
        """
        if self.conditional():
            return None
        beta = sum(1.0 - g.confidence for g in self.chain())
        beta += sum(1.0 - a.confidence for a in self.all_assumptions())
        return max(0.0, 1.0 - beta)

    def valid_dates(self):
        """The dates for which the result holds (:class:`~ddma.core.ValidDates`): those that
        every step of the chain allows, except that a step with :attr:`own_dates` speaks for
        the steps below it. None: no step names an end, the system is taken as one that does
        not change."""
        out, todo, seen = None, [self], set()
        while todo:
            g = todo.pop()
            if id(g) in seen:
                continue
            seen.add(id(g))
            if g.dates is not None:
                out = g.dates if out is None else out.intersect(g.dates)
            if not g.own_dates:
                todo.extend(g.depends_on)
        return out

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); ``depends_on`` is given recursively."""
        oc = self.overall_confidence()
        dates = self.valid_dates()
        return {
            "type": "guarantee",
            "claim": self.claim.to_dict() if hasattr(self.claim, "to_dict") else _plain(self.claim),
            "assumptions": [a.to_dict() for a in self.assumptions],
            "confidence": float(self.confidence),
            "sources": [s.to_dict() for s in self.sources],
            "status": self.status,
            "depends_on": [g.to_dict() for g in self.depends_on],
            "note": self.note,
            "results": list(self.results),
            "conditional": self.conditional(),
            "overall_confidence": oc,
            **({} if self.time_scope is None else {"time_scope": self.time_scope.to_dict()}),
            **(
                {}
                if self.constant_scope is None
                else {"constant_scope": self.constant_scope.to_dict()}
            ),
            **({} if self.data is None else {"data": self.data.to_dict()}),
            **({} if dates is None else {"valid_dates": dates.to_dict()}),
            **({"own_dates": True} if self.own_dates else {}),
        }

    def describe(self) -> str:
        """One line: claim, confidence or 'conditional', status, sources, register IDs, and
        the time scope, the constant scope and the dates for which it holds when set."""
        oc = self.overall_confidence()
        conf = "conditional" if oc is None else f"confidence {oc:g}"
        src = "; ".join(str(s) for s in self.sources) or "no source"
        ids = f"; {', '.join(self.results)}" if self.results else ""
        when = "" if self.time_scope is None else f" {self.time_scope.describe()}"
        if self.constant_scope is not None:
            when += f" {self.constant_scope.describe()}"
        if self.data is not None:
            when += f" {self.data.describe()}"
        dates = self.valid_dates()
        if dates is not None:
            when += f", {dates.describe()}"
        return f"{self.claim.kind} ({conf}; {self.status}; {src}{ids}){when}"
