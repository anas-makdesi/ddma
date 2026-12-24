"""Relations whose error is measured against the energy of the signals (theory page ``R-0164``).

The other relations of ddma bound the gap of two outputs at every instant by a fixed
number :math:`\\varepsilon`. Here the gap is bounded over a whole run, and by how much input went
in. With :math:`\\|v\\|^2 = \\int_0^T |v(t)|^2 dt`, the *energy* of a signal, the bound is

.. math::

   \\|y_c - y_a\\|^2 \\le \\gamma \\|u_c - u_a\\|^2 + \\delta (\\|u_c\\|^2 + \\|u_a\\|^2)
   + \\mu \\|d_c\\|^2 - \\eta \\|d_a\\|^2 + \\dots

so twice the input allows twice the gap, and no bound on the inputs is needed beforehand. The
other relations, in return, say something at every single instant; an energy bound does so only
through :meth:`EnergyBound.peak`.

Two relation kinds use it:

- ``"energy_similarity"``: the :math:`(\\gamma, \\delta)`-similarity of Pirastehzad, van der Schaft
  and Besselink 2024 (`pirastehzad2024comparison`, Def. 1). Every run of the concrete system
  has a run of the abstraction near it, whatever the inputs of both are; the disturbance
  :math:`d_a` of the abstraction is picked for that.
- ``"energy_abstraction"``: the :math:`(\\gamma, \\delta, \\rho)`-abstraction of the same authors
  (`pirastehzad2026hierarchical`, Def. 1). An interface picks the control input of the concrete
  system and :math:`d_a`, for every feedback :math:`u_a = L x_a + v_a` with
  :math:`L^\\top L \\preceq \\rho I`.

:class:`EnergyBound` is the precision of such a relation (:attr:`ddma.core.Precision.epsilon`) and
:class:`EnergyDistance` its output match. Both kinds are defined for linear systems in continuous
time; the checks refuse anything else until a source covers it.

**What the numbers do not say.** The disturbance of the abstraction is free, and
:math:`\\gamma, \\delta` do not count what it does. A stable abstraction whose outputs determine
its state (:math:`C_a` square and invertible) and whose disturbance enters every output directly
(:math:`C_a E_a` with full row rank) follows *every* stable system with
:math:`\\gamma, \\delta` as small as wanted (R-0164, item 5), so small numbers alone do not show
that it is a good model. The weight :math:`\\eta`
(``answer_weight``) limits what the disturbance may spend; compare models at a fixed :math:`\\eta`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["EnergyBound", "EnergyDistance", "signal_energy"]

SIMILARITY = "energy_similarity"
ABSTRACTION = "energy_abstraction"
_PVB24 = "Pirastehzad et al. 2024, Def. 1"
_PVB26 = "Pirastehzad et al. 2026, Def. 1"


def signal_energy(values, times) -> float:
    """:math:`\\int |v(t)|^2 dt` of a sampled signal by the trapezoidal rule: ``values`` has one row
    per instant of ``times`` (increasing). An estimate: its error is not bounded."""
    t = np.asarray(times, dtype=float).reshape(-1)
    v = np.asarray(values, dtype=float)
    v = v.reshape(-1, 1) if v.ndim == 1 else v
    if v.ndim != 2 or len(v) != len(t) or len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("give one row of values per instant, and at least two increasing instants")
    p = np.sum(v * v, axis=1)
    return float(np.sum(np.diff(t) * (p[1:] + p[:-1])) / 2)


def _weight(value, name: str, optional: bool = True):
    if value is None and optional:
        return None
    v = float(value)
    if not (np.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be finite and > 0")
    return v


@dataclass(frozen=True, eq=False)
class EnergyBound:
    """The weights of an energy bound between a concrete and an abstract run (see the module):

    .. math::

       V(x(T)) + \\|y_c - y_a\\|^2 \\le \\gamma \\|u_c - u_a\\|^2
       + \\delta (\\|u_c\\|^2 + \\|u_a\\|^2) + \\mu \\|d_c\\|^2 - \\eta \\|d_a\\|^2
       + \\zeta \\|v_a\\|^2 + V(x(0)).

    - ``gap_weight`` :math:`\\gamma > 0`: what a difference of the inputs costs;
    - ``input_weight`` :math:`\\delta > 0`: what the size of the inputs costs, also when they agree
      (not the probability error, which ddma writes :math:`\\delta` too);
    - ``disturbance_weight`` :math:`\\mu`: the disturbance of the concrete system;
    - ``answer_weight`` :math:`\\eta`: what the disturbance of the abstraction, picked in answer,
      may spend. None for :math:`\\mu` or :math:`\\eta` means that a positive number exists (the
      definition of the source asks no more) and is not known;
    - ``virtual_weight`` :math:`\\zeta` and ``feedback_bound`` :math:`\\rho`: the added input
      :math:`v_a` of an abstract controller :math:`u_a = L x_a + v_a`, and the limit
      :math:`L^\\top L \\preceq \\rho I` on its gain (``energy_abstraction`` only);
    - ``external``: None when :math:`u_c, u_a` are the inputs of the two systems. A number
      :math:`k`: the compared signals are the first :math:`k` columns of :math:`E`, an outside
      signal that is no control input, and :math:`d` is the rest (``energy_abstraction``);
    - ``storage``: the matrix of :math:`V(x) = x^\\top P x`, :math:`x = (x_c, x_a)`,
      :math:`P \\succ 0`. With it the bound holds at every time :math:`T \\ge 0` and from every
      pair of first states. Without it, only for whole runs (:math:`T = \\infty`, inputs with
      finite energy) from :math:`x_c = 0, x_a = 0`.

    The sources write the bound with a small :math:`\\varepsilon > 0` taken off
    :math:`\\delta, \\mu, \\zeta`, which makes it strict; the form here follows from theirs."""

    gap_weight: float
    input_weight: float
    disturbance_weight: float | None = None
    answer_weight: float | None = None
    virtual_weight: float | None = None
    feedback_bound: float | None = None
    external: int | None = None
    storage: Any = None

    def __post_init__(self):
        for name in ("gap_weight", "input_weight"):
            object.__setattr__(self, name, _weight(getattr(self, name), name, optional=False))
        for name in ("disturbance_weight", "answer_weight", "virtual_weight", "feedback_bound"):
            object.__setattr__(self, name, _weight(getattr(self, name), name))
        if self.external is not None:
            k = int(self.external)
            if k != self.external or k < 1:
                raise ValueError("external counts columns of E: a whole number >= 1")
            object.__setattr__(self, "external", k)
        if self.storage is not None:
            P = np.array(self.storage, dtype=float)
            if P.ndim != 2 or P.shape[0] != P.shape[1] or not np.all(np.isfinite(P)):
                raise ValueError("storage must be a square matrix of finite numbers")
            if not np.allclose(P, P.T, rtol=1e-9, atol=1e-12 * float(np.abs(P).max(initial=0.0))):
                raise ValueError("storage must be symmetric")
            P = (P + P.T) / 2
            # scaled to a diagonal of ones, so that the units of the states do not matter
            r = 1 / np.sqrt(np.maximum(np.diag(P), np.finfo(float).tiny))
            if not (np.all(np.diag(P) > 0) and np.linalg.eigvalsh(P * np.outer(r, r))[0] > 0):
                raise ValueError("storage must be positive definite")
            P.setflags(write=False)
            object.__setattr__(self, "storage", P)

    def input_matrix(self, m: int) -> np.ndarray:
        """The matrix of the part :math:`\\gamma |u_c - u_a|^2 + \\delta (|u_c|^2 + |u_a|^2)` as a
        quadratic form in :math:`(u_c, u_a)`, each with ``m`` entries: :math:`\\bar Q(\\gamma,
        \\delta)` of `pirastehzad2024comparison`, eq. (32)."""
        g, d = self.gap_weight, self.input_weight
        return np.kron(np.array([[g + d, -g], [-g, g + d]]), np.eye(int(m)))

    @property
    def same_input_gain(self) -> float:
        """:math:`\\sqrt{2 \\delta}`: with :math:`u_c = u_a = u`, no disturbance of the concrete
        system and zero first states, :math:`\\|y_c - y_a\\| \\le \\sqrt{2\\delta}\\,\\|u\\|`
        (`pirastehzad2024comparison`, Prop. 3 (b), for systems without disturbance; the same
        step works with one, [elementary])."""
        return float(np.sqrt(2.0 * self.input_weight))

    def start_cost(self, x_c, x_a) -> float:
        """:math:`V(x_c, x_a)`, what a pair of first states adds to the bound."""
        x = np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in (x_c, x_a)])
        if not np.any(x):
            return 0.0
        if self.storage is None:
            raise ValueError("this bound has no storage: it speaks of runs from zero first states")
        if len(x) != len(self.storage):
            raise ValueError(f"the storage is for {len(self.storage)} states, not {len(x)}")
        return float(x @ self.storage @ x)

    def total(
        self,
        input_gap: float,
        inputs: float,
        *,
        disturbance: float = 0.0,
        answer: float = 0.0,
        virtual: float = 0.0,
        start: float = 0.0,
    ) -> float:
        """The right-hand side, a bound on :math:`\\|y_c - y_a\\|^2`, from energies (squared norms):
        ``input_gap`` :math:`= \\|u_c - u_a\\|^2`, ``inputs`` :math:`= \\|u_c\\|^2 + \\|u_a\\|^2`,
        ``disturbance`` :math:`= \\|d_c\\|^2`, ``answer`` :math:`= \\|d_a\\|^2`, ``virtual``
        :math:`= \\|v_a\\|^2`, ``start`` from :meth:`start_cost`. An ``answer`` is taken off only
        when its weight is known; for the others an unknown weight raises."""
        given = {"input_gap": input_gap, "inputs": inputs, "disturbance": disturbance,
                 "answer": answer, "virtual": virtual, "start": start}  # fmt: skip
        for name, v in given.items():
            if not float(v) >= 0:
                raise ValueError(f"{name} is an energy: it must be >= 0")
        out = self.gap_weight * input_gap + self.input_weight * inputs + start
        for v, w, name in (
            (disturbance, self.disturbance_weight, "disturbance_weight"),
            (virtual, self.virtual_weight, "virtual_weight"),
        ):
            if v > 0:
                if w is None:
                    raise ValueError(f"{name} is not known, so this signal cannot be bounded")
                out += w * v
        if self.answer_weight is not None:
            out -= self.answer_weight * answer
        return float(out)

    def peak(
        self,
        C_c,
        C_a,
        input_gap: float,
        inputs: float,
        *,
        disturbance: float = 0.0,
        virtual: float = 0.0,
        start: float = 0.0,
    ) -> float:
        """A bound on :math:`|y_c(t) - y_a(t)|` at every single time :math:`t`, for
        :math:`y_c = C_c x_c`, :math:`y_a = C_a x_a` and energies as in :meth:`total`:
        :math:`\\sqrt{\\xi\\, \\text{total}}` with
        :math:`\\xi = \\lambda_{\\max}(C P^{-1} C^\\top)`, :math:`C = (C_c, -C_a)`, the smallest
        number with :math:`C^\\top C \\preceq \\xi P` (`pirastehzad2026hierarchical`, Remark 2,
        eqs. (10)-(11), which takes any such number). Needs the storage. The energy of the
        answer :math:`d_a` is left out on purpose: at time :math:`t` only what was spent up to
        :math:`t` may be taken off, so its energy over the whole run would give too small a
        number."""
        if self.storage is None:
            raise ValueError("a bound at single times needs the storage of the energy bound")
        total = self.total(input_gap, inputs, disturbance=disturbance, virtual=virtual, start=start)
        C = np.hstack(
            [np.atleast_2d(np.asarray(C_c, float)), -np.atleast_2d(np.asarray(C_a, float))]
        )
        if C.shape[1] != len(self.storage):
            raise ValueError("the output matrices do not fit the storage")
        xi = np.linalg.eigvalsh(C @ np.linalg.solve(self.storage, C.T))[-1]
        return float(np.sqrt(max(xi, 0.0) * total))

    def then(self, outer: EnergyBound, middle_disturbance: bool = True) -> EnergyBound:
        """The bound of two steps, concrete to middle (this one) and middle to abstract
        (``outer``), by the formulas in the proof of `pirastehzad2024comparison`, Prop. 1 (2).
        With :math:`a = \\mu_{23}`, :math:`b = \\eta_{12}`, :math:`k = \\min(a, b)`:

        .. math::

           \\gamma_{13} = \\frac{a \\gamma_{12} + b \\gamma_{23}}{2k},\\quad
           \\delta_{13} = \\frac{3 (a \\delta_{12} + b \\delta_{23})}{k},\\quad
           \\mu_{13} = \\frac{2 a \\mu_{12}}{k},\\quad \\eta_{13} = \\frac{2 b \\eta_{23}}{k}.

        When the middle system has no disturbance (``middle_disturbance=False``) nothing has to
        cancel and :math:`a = b = 1` [elementary]. The result has no storage: it is stated from zero
        first states. By these formulas the input weight of two steps is at least three times the
        sum of the two :math:`\\delta`; a sharper combination may exist."""
        if self.external is not None or outer.external is not None:
            raise ValueError("no rule is known for bounds on external signals")
        if self.feedback_bound is not None or outer.feedback_bound is not None:
            raise ValueError("no rule is known for bounds with an abstract feedback")
        if self.virtual_weight is not None or outer.virtual_weight is not None:
            raise ValueError("no rule is known for bounds with an added abstract input")
        a = b = 1.0
        if middle_disturbance:
            a, b = outer.disturbance_weight, self.answer_weight
            if a is None or b is None:
                raise ValueError(
                    "the middle system has a disturbance: the chain needs the answer weight of the "
                    "inner step and the disturbance weight of the outer one"
                )
        k = min(a, b)
        mu, eta = self.disturbance_weight, outer.answer_weight
        return EnergyBound(
            (a * self.gap_weight + b * outer.gap_weight) / (2 * k),
            3 * (a * self.input_weight + b * outer.input_weight) / k,
            None if mu is None else 2 * a * mu / k,
            None if eta is None else 2 * b * eta / k,
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "energy_bound",
            "gap_weight": self.gap_weight,
            "input_weight": self.input_weight,
            "disturbance_weight": self.disturbance_weight,
            "answer_weight": self.answer_weight,
            "virtual_weight": self.virtual_weight,
            "feedback_bound": self.feedback_bound,
            "external": self.external,
            "storage": None if self.storage is None else self.storage.tolist(),
        }


@dataclass(frozen=True)
class EnergyDistance:
    """Outputs compared over a whole run by the energy of their gap,
    :math:`\\int |y_c(t) - y_a(t)|^2 dt` with the Euclidean norm. The precision is an
    :class:`EnergyBound`."""

    name: str = field(default="energy_distance", init=False)

    def distance(self, y_c, y_a, times) -> float:
        """The energy of the gap of two sampled output signals (:func:`signal_energy`, an
        estimate)."""
        a, b = np.asarray(y_c, dtype=float), np.asarray(y_a, dtype=float)
        if a.shape != b.shape:
            raise ValueError("the two signals have different shapes")
        return signal_energy(a - b, times)

    def matches(self, y_left, y_right, precision=None) -> bool:
        """Raises: one pair of outputs cannot be compared, only two runs with their inputs."""
        raise ValueError(
            "an energy bound compares whole runs, not one pair of outputs: use distance and "
            "EnergyBound.total"
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "output_match", "name": self.name}


# ----------------------------------------------------------------- side conditions and rules


def _whole_space(s, skip: int = 0) -> bool:
    """True for no set, or a box without bounds (after the first ``skip`` entries): any value may be
    picked. A disturbance record counts by its support; one with a law cannot be picked."""
    from .timedomain import Uncertainty

    if isinstance(s, Uncertainty):
        if s.distribution is not None:
            return False
        s = s.support
    if s is None:
        return True
    lo, hi = getattr(s, "lo", None), getattr(s, "hi", None)
    if lo is None or hi is None:
        return False
    lo, hi = np.ravel(lo)[skip:], np.ravel(hi)[skip:]
    return bool(np.all(lo == -np.inf) and np.all(hi == np.inf))


def _starts_at_zero(system) -> bool:
    """True when the first states are {0}, or not stated (the whole space): then a bound without
    storage is read for the run from zero."""
    s = system.initial
    if _whole_space(s):
        return True
    lo, hi = getattr(s, "lo", None), getattr(s, "hi", None)
    return lo is not None and hi is not None and not (np.any(lo) or np.any(hi))


def _same_linear(a, b) -> bool:
    """The same matrices A, B, C, E of two linear systems."""

    def same(M, N):
        if M is None or N is None or 0 in (np.size(M), np.size(N)):
            return not (np.size(M) if M is not None else 0) and not (
                np.size(N) if N is not None else 0
            )
        return np.array_equal(M, N)

    return a is b or all(same(getattr(a, n), getattr(b, n)) for n in ("A", "B", "C", "E"))


def _check_linear(system, side: str, kind: str, source: str) -> None:
    from .relations import RelationError
    from .statespace import LinearSystem
    from .systems import identity_output
    from .timedomain import is_continuous_time

    if not isinstance(system, LinearSystem) or not is_continuous_time(system):
        raise RelationError(
            f"{kind} is defined for linear systems in continuous time ({source}); the {side} "
            "system is not one"
        )
    if np.any(system.c) or np.any(system.D):
        raise RelationError(f"{kind}: the {side} system has a constant term or a feedthrough "
                            f"D ({source} has none)")  # fmt: skip
    if system.measurement_noise is not None:
        raise RelationError(f"{kind}: the {side} system has measurement noise ({source})")
    if not system._linear_out and system.output_map is not identity_output:
        raise RelationError(f"{kind}: the outputs of the {side} system must be C x ({source})")


def _check_common(concrete, abstract, relation, source: str) -> EnergyBound:
    from .relations import RelationError, _generic_check

    kind = relation.kind
    _generic_check(concrete, abstract, relation)
    for system, side in ((concrete, "concrete"), (abstract, "abstract")):
        _check_linear(system, side, kind, source)
    if concrete.C.shape[0] != abstract.C.shape[0]:
        raise RelationError(f"{kind}: the two systems have different numbers of outputs")
    if not isinstance(relation.output_match, EnergyDistance):
        raise RelationError(f"{kind} compares outputs by an EnergyDistance")
    if relation.witness is not None:
        raise RelationError(
            f"{kind} relates runs, not states: no witness (first states enter through the storage)"
        )
    e = relation.precision.epsilon  # an EnergyBound: the generic check saw to it
    if e.storage is not None and len(e.storage) != concrete.n_x + abstract.n_x:
        raise RelationError(f"{kind}: the storage does not fit the states of the two systems")
    if not _whole_space(abstract.state_space):
        raise RelationError(
            f"{kind}: the answer may drive the abstraction anywhere, so its state space must be "
            "the whole space"
        )
    if e.storage is None:
        for system, side in ((concrete, "concrete"), (abstract, "abstract")):
            if not _starts_at_zero(system):
                raise RelationError(
                    f"{kind}: without a storage the bound speaks of runs from zero, but the {side} "
                    "system starts elsewhere (give initial = {0}, or a storage)"
                )
    if not _whole_space(abstract.disturbance, e.external or 0):
        raise RelationError(
            f"{kind}: the disturbance of the abstraction is picked in answer and may take any "
            f"value ({source}); this one is bounded or random"
        )
    return e


def _check_similarity(concrete, abstract, relation) -> None:
    """(gamma, delta)-similarity (`pirastehzad2024comparison`, Def. 1), concrete system on the left:
    two linear systems in continuous time, both asymptotically stable without inputs, with as many
    inputs and outputs each. Two-sided only without disturbances, where the definition is
    symmetric (Sec. IV). That the bound holds is what the relation's guarantee asserts."""
    from .relations import RelationError

    e = _check_common(concrete, abstract, relation, _PVB24)
    if relation.left != "concrete":
        raise RelationError(f"{SIMILARITY} has the concrete system on the left ({_PVB24})")
    if concrete.n_u != abstract.n_u:
        raise RelationError(f"{SIMILARITY} compares inputs: both systems need as many")
    for system, side in ((concrete, "concrete"), (abstract, "abstract")):
        if not np.max(np.linalg.eigvals(system.A).real) < 0:
            raise RelationError(f"{SIMILARITY}: the {side} system is not stable ({_PVB24})")
    if e.external is not None or e.virtual_weight is not None or e.feedback_bound is not None:
        raise RelationError(
            f"external, virtual_weight and feedback_bound belong to {ABSTRACTION}, not {SIMILARITY}"
        )
    if relation.two_sided and (concrete.n_w or abstract.n_w):
        raise RelationError(
            f"{SIMILARITY} is symmetric only for systems without disturbance (Pirastehzad et al. "
            "2024, Sec. IV); with one, state each direction as its own relation"
        )


def _check_abstraction(concrete, abstract, relation) -> None:
    """(gamma, delta, rho)-abstraction (`pirastehzad2026hierarchical`, Def. 1), abstraction on the
    left: linear systems in continuous time whose first ``external`` columns of E are the compared
    signals. The interface gives the control input of the concrete system and the disturbance of
    the abstraction, ``(u_c, d_a) = K (x_c, x_a) + G w_a``; ``Interface.concrete_inputs`` has no
    place for ``w_a`` and ``d_a``, so an interface of this kind says itself how it takes them."""
    from .relations import RelationError

    e = _check_common(concrete, abstract, relation, _PVB26)
    if relation.left != "abstract" or relation.two_sided:
        raise RelationError(f"{ABSTRACTION} has the abstraction on the left and is one-sided")
    if e.external is None or e.external > min(concrete.n_w, abstract.n_w):
        raise RelationError(
            f"{ABSTRACTION} compares external signals: give external, the number of leading "
            "columns of E that they enter by, in both systems"
        )
    if e.feedback_bound is None:
        raise RelationError(f"{ABSTRACTION} needs feedback_bound, the limit rho on the gain")
    if e.storage is None:
        raise RelationError(f"{ABSTRACTION} needs the storage, part of its definition ({_PVB26})")
    if not _whole_space(concrete.input_space):
        raise RelationError(
            f"{ABSTRACTION}: the interface may ask for any input, so the input space of the "
            f"concrete system must be the whole space ({_PVB26})"
        )
    if e.answer_weight is not None:
        raise RelationError(f"{ABSTRACTION} has no answer weight ({_PVB26})")


def _compose_similarity(inner, outer):
    """Two similarity steps with the concrete system on the left
    (`pirastehzad2024comparison`, Prop. 1 (2), with the numbers of its proof,
    :meth:`EnergyBound.then`). None when a weight that the numbers need is not known. The proof
    gives the middle system the input :math:`(u_1 + u_3)/2`, so its inputs must be free; and its
    matrices must be the same in both steps."""
    from .relations import Precision, Relation, RelationError

    r1, r2 = inner.relation, outer.relation
    if any(r is None or r.kind != SIMILARITY or r.left != "concrete" for r in (r1, r2)):
        return None
    middle = inner.abstract
    if not _same_linear(middle, outer.concrete):
        raise RelationError("the middle systems of the two steps have different matrices")
    if not (_whole_space(middle.input_space) and _whole_space(outer.concrete.input_space)):
        raise RelationError(
            f"two {SIMILARITY} steps need a middle system that takes any input (its input is the "
            "mean of the two outer ones)"
        )
    try:
        e = r1.precision.epsilon.then(r2.precision.epsilon, bool(inner.abstract.n_w))
    except ValueError:
        return None
    return Relation(SIMILARITY, "concrete", EnergyDistance(), Precision(e),
                    two_sided=r1.two_sided and r2.two_sided)  # fmt: skip
