"""An end date for an old result: how long it still holds when the system changes.

A result proven once often has some **room left**: it would also hold if every step were pushed a
little more. When the system changes at a limited speed (:class:`~ddma.core.ChangeLimit`), the
changed system is the old one plus such a push, and the result holds until the change can have
used up the room:

.. math:: \\rho_i(q, t) < \\gamma_i \\quad \\text{for every output } i,

with :math:`q` the last date for which the result was proven and :math:`\\gamma_i` the room of
output :math:`i`. Example: the next state is at most 3.9 and may be 4, so the room is 0.1. If the
system shifts by at most 0.01 more in every step, the first ten steps are covered: the shifts are
0, 0.01, ..., 0.09.

Any method that knows its room can use :func:`with_end_date`; for controllers on grids
:func:`ddma.methods.robustness_margins.end_date` calculates it.

Source: a certificate that changes at a limited speed holds until it first leaves its admissible set
(`malik2026cips`, Def. 3.1, eq. (2), and Def. 3.4, eq. (7)); "room divided by speed" follows from
that [elementary]. The room of a grid controller is in `aitsi2026specification` (eq. (5), Thms. 4
and 5). Both together: new, elementary (R-0358).
"""

from __future__ import annotations

import numpy as np

from ..bound.change import ChangeLimit, ValidDates
from .guarantees import Assumption, Citation, Guarantee, SpecificationSatisfied

__all__ = ["with_end_date"]

#: goals for which "until the end date" has a meaning
_GOALS = ("safety", "reach_avoid", "reachability")


def with_end_date(
    guarantee: Guarantee, room, change, *, since=None, sources=(), results=(), assumptions=()
) -> Guarantee:
    """``guarantee`` for a system that changes: the same claim, with the dates until which it
    still holds (:meth:`~ddma.core.Guarantee.valid_dates`).

    - ``room``: one number per output (state coordinate). The caller vouches that the claim
      stays true when in every step any :math:`e` with :math:`|e_i| <` ``room[i]`` is added to
      the next state (:math:`e_i = 0` where the room is 0), and when the system may be in every
      step the one of another date of the period. ``sources``, ``results`` and ``assumptions``
      say why.
    - ``change``: the limit on the change (:class:`~ddma.core.ChangeLimit` or a rate). Here it
      must hold for the **whole** step, known part and disturbances included, at **every** state
      and input the controller can meet; a limit that is only right at measured points is not
      enough.
    - ``since``: the date, or the period ``(first, last)``, for which the system was the one in
      the proof. Not needed, and not accepted, when the guarantee names its dates.

    The claim must be "stay safe" or "reach a target". For the second, the target counts only
    when it is reached with steps that start in the period. A result that already got an end date
    is refused, because its room is used up at that end: start again from the original result. So
    is a claim for all times, because the room is about the states after each step. With the limit
    0 the guarantee is returned as it is."""
    if not isinstance(guarantee, Guarantee):
        raise TypeError("with_end_date takes a Guarantee")
    change = ChangeLimit.of(change)
    if change is None:
        return guarantee
    goal = getattr(guarantee.claim, "specification", None)
    if not isinstance(guarantee.claim, SpecificationSatisfied) or goal not in _GOALS:
        raise ValueError(f"only results about {', '.join(_GOALS)} can get an end date")
    if any(g.own_dates for g in guarantee.chain()):
        raise ValueError(
            "the result already got an end date, or is about a plan for a system that changes: "
            "start from the original result"
        )
    scope = guarantee.time_scope
    scopes = [g.time_scope for g in guarantee.chain() if g.time_scope is not None]
    if any(s.kind == "all_times" or s.between_samples is not None for s in scopes):
        raise ValueError("the room is about the states after each step, not between them")
    known = guarantee.valid_dates()
    if known is None:
        if since is None:
            raise ValueError("since is needed: the date at which the system was the one proven")
        if not isinstance(since, ValidDates):
            a = np.asarray(since, float).reshape(-1)
            since = ValidDates(a[0], a[-1]) if a.size in (1, 2) else None
        if since is None or not np.all(np.isfinite([since.first, since.last])):
            raise ValueError("since must be a finite date or a pair of them")
        known = since
    elif since is not None:
        raise ValueError(f"the result already names its dates ({known.describe()})")
    if known.empty:
        raise ValueError("the result holds for no date")
    room = np.atleast_1d(np.asarray(room, float))
    last = change.last_date(known.last, room) if np.isfinite(known.last) else known.last
    return Guarantee(
        guarantee.claim,
        assumptions=(
            *assumptions,
            Assumption(
                "change_limit_everywhere",
                "the next states possible at two dates s and t differ by at most rho(s, t), at "
                f"every state and input the controller can meet: {change.describe()}",
                parameters={"change": change, "since": known, "room": room},
            ),
        ),
        sources=(
            *sources,
            Citation("malik2026cips", "Defs. 3.1, 3.4: a certificate that changes slowly"),
        ),
        depends_on=(guarantee,),
        note="the result holds until the change can have used up the room that the proof has left",
        results=(*results, "R-0358"),
        time_scope=scope,
        constant_scope=guarantee.constant_scope,
        dates=ValidDates(known.first, last),
        own_dates=True,
    )
