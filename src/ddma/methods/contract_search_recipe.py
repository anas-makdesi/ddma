"""Search for contracts of a linear network (Ghasemi, Sadraddini and Belta 2020) in the comparison
harness.

``ddma.contract_search.safety`` (model track, ``invariant_set`` task): the entry's linear system is
split into the parts that the entry declares (one part when it declares none), and
:func:`~ddma.methods.contract_search.find_contracts` looks for one set and one controller per part.
The method has no grid, so the budget's cells play no role. The source minimises the sets; the task
measures how much of the safe set is covered, so ddma asks for large ones, tries several settings
and keeps the largest result.
"""

from __future__ import annotations

from math import comb

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import Box, Citation, LinearSystem, split_system
from ..core.guarantee.builders import NoRecord, Scope
from .contract_search import LONG, SOURCE, LinearNetwork, find_contracts

#: the settings tried; ``k`` is given as a multiple of the largest state dimension of a part
BETAS = (0.0, 0.5, 0.8, 0.9, 0.95)
MULTIPLES = (1, 2, 3, 6)


def _split(view):
    """Lists of states and inputs per part (one part when the entry declares no inputs per part)."""
    s = view.system
    k = knowledge(view)
    net = dict((k.network if k is not None else None) or {})
    if "components" in net and "inputs" in net:
        return net["components"], net["inputs"]
    return [range(s.A.shape[0])], [range(s.B.shape[1])]


def _safe(view) -> Box:
    X, S = view.sets["X"], view.spec.sets["safe"]
    return Box(np.maximum(X.lo, S.lo), np.minimum(X.hi, S.hi))


def _size(Z, exact) -> float:
    return float(Z.volume() if exact else np.prod(2 * Z.radius()))


def _applies(b):
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    if not isinstance(b.system, LinearSystem):
        return "needs a linear system"
    U = b.sets.get("U")
    if not isinstance(U, Box) or not (np.all(np.isfinite(U.lo)) and np.all(np.isfinite(U.hi))):
        return "needs a bounded box of inputs"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "synthesis",
            "O(sum_i (n_i + m_i) k + sum_i |N_i| n_i) entries in each of 20 linear programs",
            Citation(SOURCE, "Sec. 6.1"),
            "k generators per set, N_i the parts that part i reads; with the assumed sets replaced "
            "by boxes. One program per setting tried",
        ),
        ComplexityStep(
            "query",
            "O(n_i k) entries in the linear programs, one per part (normally none for n_i = 2)",
            Citation(SOURCE, "eqs. (12), (16)"),
            "the factors of the state",
        ),
    )
)


@register(
    "ddma.contract_search.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[Citation(SOURCE, "Thm. 2, Secs. 5, 6.1"), Citation(LONG, "Thm. 2")],
    parameters={
        "parts": "the parts that the entry declares, else one part",
        "size": "large sets: the largest extra disturbance that every part tolerates",
        "beta, k": "the best of 5 values of beta and 4 numbers of generators, by volume (of the "
        "surrounding boxes for parts with many states)",
    },
    description="Ghasemi, Sadraddini and Belta 2020 on the model track "
    "(ddma.methods.contract_search): one linear program finds a zonotope and a controller of its "
    "own state for every part of a linear network, and contracts that fit together",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _contract_search_safety(view, ctx):
    s = view.system
    net = LinearNetwork(split_system(s, *_split(view)), state_set=_safe(view))
    n = max(net.n_x)
    # the exact volume needs all choices of n generators: beyond a limit, that of the boxes around
    exact = comb(MULTIPLES[-1] * n, n) <= 500_000
    best, volume = None, -np.inf
    for beta in BETAS:
        for q in MULTIPLES:
            r = find_contracts(net, "single", k=q * n, beta=beta, size="large")
            if r.found:
                Z = [c.viable[0] for c in r.contracts]
                v = sum(np.log(max(_size(z, exact), 1e-300)) for z in Z)
                if v > volume:
                    best, volume = r, v
    if best is None:
        raise ValueError("no contracts found with any setting (this proves nothing)")
    metrics = {
        "n_samples": 0,
        "representation_size": sum(
            c.viable[0].generators.size + c.actions[0].generators.size for c in best.contracts
        ),
    }
    notes = (
        f"{len(net)} part(s), each controlled from its own states only; beta = {best.beta:g}, "
        f"k = {best.k}",
    )
    return Outcome(
        _summary(best.guarantee), best, metrics, "entries of T and M", notes,
        record=NoRecord("no_abstract_system", "sets and controllers come from a linear program"),
    )  # fmt: skip
