"""Catalogue recipe of the sampled abstraction of Devonport, Saoud and Arcak 2021
(:mod:`ddma.methods.pac_abstraction`) on the shared reach-avoid grid."""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import CellSet, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import _check_pairs, _metrics, _needs_reach, _setup, _solve
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .grid_reach import REACH_SOURCE
from .pac_abstraction import (
    PAC,
    PacReachController,
    build_pac_abstraction,
    pac_sample_size,
    pac_violation_level,
)

_reach = _needs_reach()


def _no_disturbance(view):
    """None when the entry is known to have no disturbance, else why the method is refused."""
    k = knowledge(view)
    if k.w_lo is not None:
        size = np.concatenate([np.ravel(k.w_lo), np.ravel(k.w_hi)])
    elif k.flow is not None:
        size = np.ravel(k.flow.w_bar)
    else:
        return "defined for deterministic systems (not known whether this entry has a disturbance)"
    if np.any(size != 0):
        return "defined for deterministic systems (this entry has a disturbance)"
    return None


def _applies(view):
    return _reach(view) or _no_disturbance(view)


#: Under a sample limit the violation level is raised up to this at most: above 1/2 the
#: abstraction would no longer be right for most states of a cell (a choice of ddma).
LARGEST_LEVEL = 0.5


@register(
    "ddma.pac_abstraction.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_applies,
    sources=[Citation(PAC, "Alg. 1, Def. 4, Thm. 1"), REACH_SOURCE],
    parameters={
        "zeta": "options, default 0.1 (share of a cell that may be missed, the source's mu and "
        "the value of its example)",
        "beta": "options, default 0.01 (failure probability over the samples, all pairs)",
        "bound": "options pac_bound, default 'visited' (R-0097); 'paper' is Thm. 2, whose "
        "sample size grows with the number of cells",
        "grid, inputs": "those of ddma.symbolic.flow_bound",
    },
    description="successors = cells hit by samples (Devonport, Saoud and Arcak 2021), right for "
    "most states of a cell only; reach-avoid fixed point; no guarantee for one given start state",
    access="simulator",
    version="2",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|Q| |P| M) simulations, M = ceil((|Q| ln 2 + ln(|Q| |P| / beta)) / zeta) for "
                "the source's bound",
                Citation(PAC, "Alg. 1, Thm. 2"),
                "with the visited bound M depends on |Q| only through ln(|Q| |P| / beta)",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| T) for T rounds of the fixed point",
                None,
                "derived for ddma.reach_avoid",
            ),
        )
    ),
)
def _pac_reach(view, ctx):
    X, Xp, inputs = _setup(view, ctx)
    if not (np.array_equal(Xp.lo, X.lo) and np.array_equal(Xp.hi, X.hi)):
        raise NotApplicable("the uniform law on a cell needs a grid that tiles X exactly")
    _check_pairs(Xp, inputs, ctx, "pac")
    opts = ctx.budget.options
    zeta, beta = float(opts.get("zeta", 0.1)), float(opts.get("beta", 0.01))
    bound = str(opts.get("pac_bound", "visited"))
    if ctx.samples_left is not None:
        pairs = Xp.n_cells * len(inputs)
        most = ctx.samples_left // pairs
        visited = min(Xp.n_cells, 3**view.n_x) if bound == "visited" else None
        rule = dict(bound=bound, max_visited=visited)
        if pac_sample_size(Xp.n_cells, pairs, zeta, beta, **rule) > most:
            largest = max(zeta, LARGEST_LEVEL)
            least = pairs * pac_sample_size(Xp.n_cells, pairs, largest, beta, **rule)
            if least > ctx.samples_left:
                raise NotApplicable(f"sample limit: needs at least {least:,} samples")
            zeta = pac_violation_level(Xp.n_cells, pairs, most, beta, **rule)
    abst = build_pac_abstraction(
        view.simulate, Xp, inputs, zeta, beta,
        bound=bound, rng=ctx.rng("pac-samples"), time=view.time,
    )  # fmt: skip
    ctrl = PacReachController(_solve(view, abst), abst, time=view.time)
    g = ctrl.guarantee
    notes = (
        f"M = {abst.n_samples} samples per (cell, input) pair ({abst.bound} bound); confidence "
        f"{1 - abst.beta:.6g} that every pair misses at most {abst.violation:.3g} of its cell",
        f"one move from a random state of a cell succeeds with probability at least "
        f"{1 - abst.violation:.3g}; the {ctrl.steps} move(s) of the longest run with at least "
        f"{g.claim.probability:.3g}, for more than one move only if the state were drawn again in "
        "its cell before every move (Thm. 1 of the source): real runs of more than one move "
        "have no guarantee (R-0097)",
        f"at most {int(abst.n_visited.max())} cells hit by one pair",
    )
    n_sim = abst.X.n_cells * abst.U.n_cells * abst.n_samples
    return Outcome(
        _summary(g), CellSet(ctrl), _metrics(abst, ctrl, n_sim), "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
