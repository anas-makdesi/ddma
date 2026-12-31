"""From the model to the real system by subtracting the distance (core part 15; ``R-0242``, item 3;
``R-0313``; new, unpublished).

Let a controller of the model reach a goal with probability :math:`p`, or cost :math:`J` on average.
The controller of the real system that answers its inputs as the distance :math:`D` assumes
(:mod:`ddma.core.relation.run_distance`, :mod:`ddma.core.relation.gaussian_distance`) then

- reaches the goal with probability at least :math:`p - D` (:func:`carry_probability`), where
  :math:`p` belongs to the goal **made harder** by the size :math:`\\varepsilon` of the gap that
  :math:`D` allows: every set to be in is shrunk by :math:`\\varepsilon`, every set to be avoided
  is grown by it;
- costs at most :math:`J + L D` on average (:func:`carry_cost`), when the cost of a run changes by
  at most :math:`L` times the gap.

The one-step version of the first statement is `haesaert2017verification`, Thm. 3; for metrics
between random games `dealfaro2008game`, Sec. 3.

**Runs that end early.** A distance may count only until a run ends (``until`` in its claim). Then
both of these are needed, and the functions refuse to go on without them: on the model a run
that ends early counts as failed (or costs the largest cost), and the chance that the *real* system
ends its run is subtracted too. For a chain (:func:`~ddma.core.chain_distances`) this
chance has to cover every end that is not one of the model, also those of the systems in the middle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..guarantee.guarantees import (
    Assumption,
    Citation,
    Guarantee,
    SatisfiedWithProbability,
    _claim_dict,
)
from .goals import Goal, goal_needs
from .run_distance import GapAbove, LargestGap, Mismatch, RandomDistance, SumOfGaps

__all__ = ["AverageCostBound", "carry_cost", "carry_probability"]

RESULTS = ("R-0242", "R-0313")
#: what a goal may need: something a run of outputs decides, step by step
_FITS = frozenset({"order", "steps", "any_direction", "every_run"})


@dataclass(frozen=True, eq=False)
class AverageCostBound:
    """A run of ``horizon`` steps of the real system costs at most ``value`` on average for the
    cost ``problem``, whatever the disturbance does (the claim of a guarantee)."""

    problem: str
    value: float
    horizon: int | None = None
    kind: str = field(default="average_cost_bound", init=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return _claim_dict(self)


def _claim(distance) -> RandomDistance:
    if not isinstance(distance, Guarantee) or not isinstance(distance.claim, RandomDistance):
        raise TypeError("distance must be a guarantee with the claim RandomDistance")
    return distance.claim


def _steps(claim, horizon):
    if claim.horizon is not None and (horizon is None or horizon > claim.horizon):
        needs = "is not known to be decided after a number of steps" if horizon is None else (
            f"needs {horizon} steps"
        )  # fmt: skip
        raise ValueError(f"the distance holds for {claim.horizon} steps, the goal {needs}")


def _end(claim, model_end_fails, real_end) -> float:
    """The chance that the real system ends its run, once everything about ends is stated."""
    if real_end is not None and not 0 <= real_end <= 1:
        raise ValueError("real_end must be a probability")
    if claim.until and (not model_end_fails or real_end is None):
        raise ValueError(
            f"the distance counts only until a run ends ({claim.until}). State that such a run "
            "of the model counted as failed, with the largest cost (model_end_fails=True), and "
            "give the chance real_end that the real system ends its run (0 if only the model can; "
            "in a chain the systems in the middle count too)"
        )
    return float(real_end or 0.0)


def _stated(text: str, claim) -> Assumption:
    if claim.until:
        text += f"; a run of the model that ended early ({claim.until}) counted as failed"
    return Assumption("model_value", text, certified=False)


def _wrap(claim, distance, model, assumption, note) -> Guarantee:
    return Guarantee(
        claim,
        assumptions=(assumption,),
        depends_on=(distance,) if model is None else (distance, model),
        sources=(Citation("haesaert2017verification", "Thm. 3 (an error per step)"),),
        results=RESULTS,
        note=note,
    )


def carry_probability(
    distance: Guarantee,
    goal,
    probability: float,
    *,
    harder_by: float = 0.0,
    model: Guarantee | None = None,
    model_end_fails: bool = False,
    real_end: float | None = None,
) -> Guarantee:
    """The real system meets ``goal`` with probability at least ``probability`` minus the distance:
    a guarantee with the claim :class:`~ddma.core.SatisfiedWithProbability`.

    - ``distance``: a guarantee with a :class:`~ddma.core.RandomDistance` for the cost
      :class:`~ddma.core.GapAbove` or :class:`~ddma.core.Mismatch`.
    - ``goal``: a :class:`~ddma.core.Goal` (or what it accepts) about the outputs, for the *real*
      system. A distance over :math:`N` steps needs a goal with ``horizon`` at most :math:`N`.
    - ``probability``: that of the *harder* goal on the model, reached by the controller that is
      used. ``harder_by``: by how much its sets were shrunk (and the sets to avoid grown), in the
      norm of the distance; at least the :math:`\\varepsilon` of the distance.
    - ``model``: the guarantee behind ``probability``. If its claim is a
      :class:`~ddma.core.SatisfiedWithProbability`, its number and its number of steps must fit.
      That it speaks about the *harder* goal can't be read from it, so this stays an assumption of
      the result.
    - ``model_end_fails``, ``real_end``: runs that end early (module docstring)."""
    claim = _claim(distance)
    if isinstance(claim.cost, GapAbove):
        epsilon = claim.cost.epsilon
    elif isinstance(claim.cost, Mismatch):
        epsilon = 0.0
    else:
        raise TypeError("a probability needs a distance that is a chance (GapAbove or Mismatch); "
                        "an average gap says nothing about a goal")  # fmt: skip
    if not 0 <= probability <= 1:
        raise ValueError("probability must lie in [0, 1]")
    if not harder_by >= epsilon:
        raise ValueError(
            f"the two systems may be {epsilon:g} apart, so the probability must be that of a goal "
            f"made harder by at least {epsilon:g} (harder_by)"
        )
    goal = goal if isinstance(goal, Goal) else Goal(goal)
    more = goal_needs(goal) - _FITS
    if more:
        raise ValueError(f"a distance between outputs says nothing about {', '.join(sorted(more))}")
    _steps(claim, goal.horizon)
    if model is not None and isinstance(model.claim, SatisfiedWithProbability):
        if model.claim.probability < probability:
            raise ValueError("the guarantee of the model gives a smaller probability")
        # safe for ever is safe for N steps; reached some day is not reached within N steps
        longer = model.claim.horizon is None and goal.specification == "safety"
        if model.claim.horizon != goal.horizon and not longer:
            raise ValueError("the guarantee of the model is about another number of steps")
    end = _end(claim, model_end_fails, real_end)
    value = max(0.0, float(probability) - claim.value - end)
    text = goal.describe()
    assumption = _stated(
        f"the model meets the goal made harder by {harder_by:g} with probability at least "
        f"{probability:g}", claim)  # fmt: skip
    note = f"{probability:g} on the model, minus the distance {claim.value:g}"
    note += f", minus {end:g} for runs of the real system that end early" if end else ""
    return _wrap(
        SatisfiedWithProbability(text, value, goal.horizon), distance, model, assumption, note
    )


def carry_cost(
    distance: Guarantee,
    problem: str,
    cost: float,
    *,
    horizon: int | None = None,
    slope: float | None = None,
    largest: float | None = None,
    model: Guarantee | None = None,
    model_end_fails: bool = False,
    real_end: float | None = None,
) -> Guarantee:
    """The average cost of a run of the real system is at most ``cost`` plus what the distance
    allows: a guarantee with the claim :class:`AverageCostBound`.

    ``cost``: the average cost on the model of the controller that is used. ``horizon``: the
    number of steps that the cost reads (default: that of the distance). What is added depends
    on the cost of the distance :math:`D`:

    - :class:`~ddma.core.SumOfGaps`: :math:`L D`, when the cost is a sum over the steps and each
      term changes by at most :math:`L` (``slope``) times the gap at that step;
    - :class:`~ddma.core.LargestGap`: :math:`L D`, when the cost of the whole run changes by at
      most :math:`L` times the largest gap;
    - :class:`~ddma.core.GapAbove` or :class:`~ddma.core.Mismatch`: :math:`B D`, when no run costs
      more than :math:`B` (``largest``) or less than 0. ``cost`` is then the average, on the model,
      of the largest cost that any run within :math:`\\varepsilon` of the model's run can have.

    With a distance that counts only until a run ends (module docstring) ``largest`` is needed too,
    and a run that ends early costs that much on the model and on the real system."""
    claim = _claim(distance)
    horizon = claim.horizon if horizon is None else horizon
    _steps(claim, horizon)
    end = _end(claim, model_end_fails, real_end)
    for name, v in (("cost", cost), ("slope", slope), ("largest", largest)):
        if v is not None and not 0 <= v < float("inf"):
            raise ValueError(f"{name} must be a finite number >= 0")
    if (claim.until or end) and largest is None:
        raise ValueError("runs that end early need the largest cost of a run (largest)")
    if isinstance(claim.cost, (SumOfGaps, LargestGap)):
        if slope is None:
            raise ValueError("give slope: how much the cost changes per unit of the gap")
        extra, what = slope * claim.value, f"the cost on the model is {cost:g} on average and "
        what += f"changes by at most {slope:g} per unit of the "
        what += "gap in each step" if isinstance(claim.cost, SumOfGaps) else "largest gap"
    elif isinstance(claim.cost, (GapAbove, Mismatch)):
        if largest is None:
            raise ValueError("give largest: the most that a run can cost")
        extra = largest * claim.value
        what = f"the largest cost within the allowed gap is {cost:g} on average on the model"
    else:
        raise TypeError("no rule for a distance with this cost")
    value = float(cost) + extra + end * (largest or 0.0)
    if largest is not None:
        value = min(value, float(largest))
        what += f"; every run costs between 0 and {largest:g}"
    note = f"{cost:g} on the model plus {value - cost:g}"
    assumption = _stated(what, claim)
    return _wrap(AverageCostBound(problem, value, horizon), distance, model, assumption, note)
