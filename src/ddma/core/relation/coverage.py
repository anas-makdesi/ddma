"""Relations that hold for most states of a cell, and what they are worth (R-0097).

A usual relation asks its move condition of *every* related pair of states. A method that
samples each cell can only say that the condition fails on a small part of the cell. The
record :class:`MostStates` says so on the relation (:attr:`ddma.core.Relation.coverage`), and
a kind of the registry that needs it is *partial* (:attr:`ddma.core.RelationKind.partial`):
the ``pac_alternating_simulation`` of Devonport, Saoud and Arcak 2021, Def. 4, and the
``sampled_run_alternating_simulation`` of Coppola, Peruffo and Mazo 2026, Def. 12 (R-0105).

Such a relation is **not** an alternating simulation. The states where the move condition
fails are few, but a closed loop can visit them at every run: the successors of a whole cell
may land exactly there. With cells :math:`A = [0, 1)`, :math:`B = [1, 2)`,
:math:`C = [2, 3)`, one input, :math:`f = 1.95` on :math:`A`, and on :math:`B`
:math:`f(x) = 1.5` for :math:`x < 1.9` and :math:`2.5` otherwise, the abstraction
:math:`A \\to B \\to B` misses one tenth of :math:`B`, yet every run from :math:`A` is in
:math:`C` after two steps. Coppola, Peruffo and Mazo make this point about one-step samples
with such an example (arXiv:2211.01793, Sec. 3.3, Example 1) and about Devonport et
al. 2021 in particular (2026, related work). So a controller refined through such a relation
has only the guarantees of :func:`success_probability`, and :func:`ddma.core.refine` refuses it.

Three numbers stay apart: the violation level :math:`\\zeta` of the coverage (share of a cell
on which the condition may fail), the confidence :math:`1 - \\beta` over the draw of the
samples (on the relation's guarantee), and the probability of success computed here (over the
state, never multiplied with the confidence).
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import Any

from ..guarantee.guarantees import (
    Assumption,
    Citation,
    Guarantee,
    RelationHolds,
    SatisfiedForMostStates,
    _plain,
)

__all__ = ["MostStates", "success_probability", "most_states_guarantee"]

_PAC = "devonport2021symbolic"


@dataclass(frozen=True, eq=False)
class MostStates:
    """The move condition of a relation holds for most states only.

    For every abstract state :math:`q` and enabled abstract input :math:`p`, a state drawn
    from the law :math:`\\lambda_q` on the states related to :math:`q` fails the move
    condition with probability at most :math:`\\zeta`.

    With ``start="all"`` there is one law for the first state over **all** states of the
    system instead of one per cell: the first states from which some input sequence of ``moves``
    moves leaves the abstraction have probability at most :math:`\\zeta` (Coppola, Peruffo and
    Mazo 2026, the set of Def. 11, which contains that of Def. 12). Single cells may
    then be missed altogether.

    - ``violation``: :math:`\\zeta \\in [0, 1)` (the source writes :math:`\\mu`).
    - ``law``: the laws :math:`\\lambda_q`: a text, or the record of the sampling law, e.g.
      a :class:`~ddma.core.PerCellLaw` with placement ``"uniform"`` (the others have no law).
    - ``moves``: how many consecutive moves one draw covers: for **every abstract
      controller**, with probability at least :math:`1 - \\zeta` over the first state, all of
      its first ``moves`` moves are matched. 1 for Def. 4 of Devonport et al. 2021. For more
      moves it is not enough that this holds for each fixed input sequence: a controller that
      chooses its next input from the cell it reached can fail always (R-0097).
    """

    violation: float
    law: Any = "uniform on each cell"
    moves: int = 1
    start: str = "cell"

    def __post_init__(self):
        v = float(self.violation)
        if not 0.0 <= v < 1.0:
            raise ValueError("violation must lie in [0, 1)")
        m = index(self.moves)
        if m < 1:
            raise ValueError("moves must be at least 1")
        if getattr(self.law, "placement", "uniform") != "uniform":
            raise ValueError(
                f"points placed as {self.law.placement!r} do not follow one law in the cell "
                "(PerCellLaw.law is None), so no share of states can be stated from it"
            )
        if self.start not in ("cell", "all"):
            raise ValueError("start must be 'cell' (one law per cell) or 'all' (one law for all)")
        object.__setattr__(self, "violation", v)
        object.__setattr__(self, "moves", m)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "most_states",
            "violation": self.violation,
            "law": _plain(self.law),
            "moves": self.moves,
            **({"start": self.start} if self.start != "cell" else {}),
        }


def _steps(steps) -> int:
    n = index(steps)
    if n < 1:
        raise ValueError("steps must be at least 1")
    return n


def success_probability(
    coverage: MostStates,
    steps: int,
    *,
    redrawn: bool = False,
    density_ratio: float | None = None,
    won: float | None = None,
) -> float:
    """Lower bound on the probability that ``steps`` moves of the closed loop are all matched
    by the abstraction, for a first state drawn from the law of its cell (R-0097).

    - ``steps <= coverage.moves``: :math:`1 - \\zeta`, with no further assumption.
    - ``redrawn=True``: :math:`(1 - \\zeta)^m`. This is Theorem 1 of Devonport et al. 2021,
      which we read as redrawing the state from the law of its cell before **every** move. A
      deterministic system does not do that, so it says nothing about its real runs.
    - ``density_ratio=k``: :math:`(1 - \\zeta) \\max(0, 1 - k \\zeta)^{m - H}` with
      :math:`H` = ``coverage.moves``. It assumes that at every step from :math:`H` on, given
      the current cell and abstract input and that all earlier moves were matched, the state
      has a law with density at most :math:`k \\ge 1` with respect to the law of the cell
      [elementary, ddma's own]. Coppola et al. 2026, Prop. 24, bound longer runs from another
      assumption: an invertible map whose inverse has a known Lipschitz constant (corrected in
      R-0105).

    - ``won``: only for a coverage with ``start="all"``, and needed there: the probability
      :math:`\\mu(W)` of the starts :math:`W` the controller wins. The first state is then drawn
      from its law restricted to :math:`W`, and the bound is
      :math:`\\max(0, 1 - \\zeta / \\mu(W))` for ``steps <= coverage.moves`` [elementary].

    Without ``redrawn`` or ``density_ratio``, more than ``coverage.moves`` steps raise
    ``ValueError``: no positive bound holds in general (module docstring).
    """
    m = _steps(steps)
    z = coverage.violation
    if (won is None) != (coverage.start == "cell"):
        raise ValueError(
            "one law for all first states: give won, the probability of the starts that are won"
            if won is None
            else "won is for a coverage with start='all'"
        )
    if won is not None:
        w = float(won)
        if not 0.0 < w <= 1.0:
            raise ValueError("won must lie in (0, 1]")
        if redrawn or density_ratio is not None:
            raise ValueError("redrawn and density_ratio are for one law per cell")
        if m <= coverage.moves:
            return max(0.0, 1.0 - z / w)
    if redrawn and density_ratio is not None:
        raise ValueError("give redrawn or density_ratio, not both")
    if density_ratio is not None:
        k = float(density_ratio)
        if not 1.0 <= k < float("inf"):
            raise ValueError("a density ratio is a finite number of at least 1")
    if z == 0.0 and (density_ratio is not None or redrawn):
        return 1.0
    if m <= coverage.moves:
        return 1.0 - z
    if redrawn:
        return (1.0 - z) ** m
    if density_ratio is not None:
        return (1.0 - z) * max(0.0, 1.0 - k * z) ** (m - coverage.moves)
    raise ValueError(
        f"the relation covers {coverage.moves} move(s) from a drawn state, not {m}: the run may "
        "enter the uncovered part of a cell every time, so no probability above 0 follows. "
        "Assume a bound on the density of the state inside its cell (density_ratio), or ask "
        "for the source's statement about redrawn states (redrawn=True), R-0097"
    )


def most_states_guarantee(
    abstraction,
    specification: str,
    steps: int,
    *,
    redrawn: bool = False,
    density_ratio: float | None = None,
    won: float | None = None,
) -> Guarantee:
    """The guarantee of a closed loop whose controller was found on ``abstraction``, a relation
    with a :class:`MostStates` coverage: from a state drawn from the law of its cell, the
    outputs of the first ``steps`` moves stay within the precision of the relation of an
    abstract run that satisfies ``specification``, with probability at least
    :func:`success_probability`.

    ``steps`` is the number of moves after which the specification is decided (the horizon of
    a bounded goal). Beyond ``coverage.moves`` steps the guarantee rests on an assumption
    ddma cannot check (``"state_redrawn"`` or ``"state_density"``), so it is conditional. The
    confidence over the samples is that of the relation's guarantee, on which this one depends.

    The first state is drawn from the whole cell, also when only some of its states are
    initial states of the concrete system: nothing is said about one given initial state.

    For a coverage with ``start="all"``, ``won`` is needed and the first state is drawn among
    the starts that are won (:func:`success_probability`).

    Raises ``ValueError`` when the relation has no such coverage or when more is asked than it
    gives.
    """
    r = getattr(abstraction, "relation", None)
    cov = getattr(r, "coverage", None)
    if cov is None:
        raise ValueError("the relation holds for all states or is missing: no coverage to use")
    m = _steps(steps)
    p = success_probability(cov, m, redrawn=redrawn, density_ratio=density_ratio, won=won)
    base = [
        g
        for g in abstraction.guarantees
        if isinstance(g.claim, RelationHolds) and g.claim.relation is r
    ]
    # one draw covers these moves: that is what the relation itself says
    sources = tuple(s for g in base for s in g.sources)
    assumptions, status, reading = (), None, "drawn_start"
    if m > cov.moves and redrawn:
        reading = "redrawn"
        sources = (Citation(_PAC, "Thm. 1"),)
        assumptions = (
            Assumption(
                "state_redrawn",
                "before every move the state is drawn anew from the law of its cell; false for "
                "a real run of a deterministic system",
                certified=False,
                source=Citation(_PAC, "Thm. 1 (product measure)"),
                results=("R-0097",),
            ),
        )
    elif m > cov.moves:
        reading, status = "density", "new_unproven"
        assumptions = (
            Assumption(
                "state_density",
                "at every step k >= moves, given the cell, the abstract input and that all earlier "
                "moves were matched, the state has density <= density_ratio with respect to the "
                "law of the cell",
                parameters={"density_ratio": float(density_ratio), "moves": cov.moves},
                certified=False,
                results=("R-0097",),
            ),
        )
    law, where = cov.law, "in its cell"
    if won is not None:
        law, where = f"{cov.law}, restricted to the starts that are won", "among those won"
    return Guarantee(
        SatisfiedForMostStates(specification, p, m, reading, law),
        assumptions=assumptions,
        sources=sources,
        status=status,
        depends_on=tuple(base),
        results=("R-0097",) if won is None else ("R-0105",),
        note=f"probability over the first state {where}; the confidence over the samples is "
        "separate",
    )
