"""One ellipsoid and one linear feedback per part of a linear network, in the safety task (model
track; :mod:`ddma.methods.network_certificates`).

``ddma.network_certificates.safety``: the entry's linear system is split into the parts that the
entry declares. Each part gets the largest ellipsoid that it can keep whatever its neighbours do
inside their own sets, and contracts join the parts. No grid; the work grows with the number of
different parts and with the size of the largest part, not with the size of the network.

Applies to linear entries in discrete time that declare their parts and the inputs of each part, and
whose safe set and input set have 0 inside.
"""

from __future__ import annotations

from dataclasses import replace

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import Citation, split_system
from ..core.guarantee.builders import NoRecord, Scope
from .invariant_ellipsoids_recipe import _applies as _ellipsoid_applies
from .invariant_ellipsoids_recipe import _state_box


def _parts(b) -> dict:
    k = knowledge(b)
    return dict((k.network if k is not None else None) or {})


def _applies(b):
    why = _ellipsoid_applies(b)
    if why:
        return why
    net = _parts(b)
    if "components" not in net or "inputs" not in net:
        return "needs an entry that declares its parts and the inputs of each part"
    return None


@register(
    "ddma.network_certificates.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation("saoud2018composition", "Thm. 2"),
        Citation("chen2021safety", "Thm. 2"),
        Citation("fochesato2025synthesis", "(8), Thm. 3.3"),
    ],
    parameters={
        "scale": "the neighbours are first assumed in t times their safe set, t = 1, 0.9, ..., 0.1",
        "rounds": "at most 3: the promises are improved with what was proven before",
        "limits": "state box and u_i = K_i x_i in the input box on the whole ellipsoid",
    },
    description="one ellipsoid with one linear feedback per part of a linear network, each proven "
    "alone in exact arithmetic, joined by contracts",
    access="model",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "search",
                "O(sum_i p_i^3) per step of the solver, per alpha and per round, "
                "p_i = n_i (n_i + 1) / 2 + m_i n_i",
                None,
                "derived: one semidefinite program per part, dense linear algebra; parts that are "
                "alike are solved once",
            ),
            ComplexityStep(
                "check",
                "O(sum_i n_i^3 + size of the coupling) operations",
                None,
                "derived: one factorisation per part, interval arithmetic for the coupling",
            ),
        )
    ),
)
def _network_certificates_safety(view, ctx):
    from .network_certificates import find_certificates

    system = replace(view.system, state_space=_state_box(view), input_space=view.sets.get("U"))
    parts = _parts(view)
    net = split_system(system, parts["components"], parts["inputs"])
    found = find_certificates(net, alpha=ctx.budget.options.get("alpha"))
    n, m = [c.n_x for c in net.components], [c.n_u for c in net.components]
    return Outcome(
        _summary(found.guarantee),
        found,
        {"representation_size": sum(a * (a + 1) // 2 + a * b for a, b in zip(n, m))},
        "numbers in all P_i and K_i",
        (f"{len(n)} parts, each controlled from its own states only",),
        record=NoRecord("no_abstract_system", "one set per part, joined by contracts"),
    )
