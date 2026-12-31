"""Catalogue recipe of the symbolic models of the agents of a network (Samari, Nejati and Lavaei
2026, :mod:`ddma.methods.sampled_network`), safety task.

- ``ddma.sampled_network.safety``: the state is split into agents that do not share an input,
  each agent gets a symbolic model from runs of its own equations, with the states of its
  neighbours as an arbitrary signal in X, and a local safety controller.

The splitting and the neighbours are read from the zeros of the entry's Jacobian bounds, and so are
the two Lipschitz matrices. The source needs less (not even who the neighbours are), but a set
for the whole coupling signal instead.
"""

from __future__ import annotations

import math

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _needs, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import Box, Citation, DiscreteTimeSystem, finest_parts, split_system
from ..core.guarantee.builders import NoRecord, Scope, register_no_record_kind
from .sampled_network import SNL, build_network_model

#: most states of one agent, and most neighbouring states of one agent
MAX_AGENT_STATES = 2
MAX_NEIGHBOURS = 3
#: most agents of which the record holds the product model
MAX_PRODUCT_AGENTS = 2
#: most pairs (state, input) of that product
MAX_PRODUCT_PAIRS = 10**6

register_no_record_kind(
    "one_model_per_agent",
    "the result keeps one abstract system per agent of a network, each with its own relation; the "
    "record of the whole network would be their product, whose size is exponential in the number "
    "of agents",
    replace_existing=True,
)


def _network(system, k):
    """The entry taken apart into agents that share no input, from the zeros of its Jacobian
    bounds."""
    return split_system(system, depends=np.maximum(np.abs(k.J_lo), np.abs(k.J_hi)))


def _applies(b):
    why = _needs("safety", "bounded", "jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None or np.any(np.asarray(k.w_lo) != 0) or np.any(np.asarray(k.w_hi) != 0):
        return "needs a system without disturbance"
    if not hasattr(b.sets.get("U"), "lo"):
        return "needs a box input set"
    acts = (np.asarray(k.J_lo) != 0) | (np.asarray(k.J_hi) != 0)
    states, _ = finest_parts(acts)
    if len(states) < 2:
        return "needs a network: at least two groups of states that share no input"
    if max(map(len, states)) > MAX_AGENT_STATES:
        return f"needs agents with at most {MAX_AGENT_STATES} states"
    near = [np.setdiff1d(np.flatnonzero(acts[list(s), : b.n_x].any(axis=0)), s) for s in states]
    if max(map(len, near)) > MAX_NEIGHBOURS:
        return f"needs at most {MAX_NEIGHBOURS} neighbouring states per agent"
    return None


@register(
    "ddma.sampled_network.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(SNL, "Defs. 3 to 6, Thm. 2, Alg. 1"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "agents": "finest splitting of the states in which no input acts on two groups, from the "
        "zeros of the entry's Jacobian bounds",
        "cells": "options['agent_cells'] (default: 4 x budget cells for one state, budget cells "
        "for two) per axis of an agent",
        "samples": "options['agent_samples'] (default 3) per cell and axis",
        "coupling_samples": "options['coupling_samples'] (default 5) per neighbouring state",
        "inputs": "options['input_cells'] (default 5) points per input axis, ends included",
        "lipschitz": "largest absolute values of the entry's Jacobian bounds",
    },
    description="a symbolic model per agent from runs of the agent, the neighbours an arbitrary "
    "signal in X (Samari, Nejati and Lavaei 2026, with ddma's least invariant level instead of "
    "the fitted function), maximal local safety controllers",
    access="simulator",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(M |P_i| N_x N_w) runs of an agent, for M agents, |P_i| inputs and N_x x N_w "
                "samples of one agent's state and coupling signal",
                None,
                "derived; linear in the number of agents, exponential in the size of one agent",
            ),
            ComplexityStep(
                "precision",
                "O(M |P_i| |Q_i| N_w N_eps) for N_eps samples within the precision of a cell",
                None,
                "derived: each pair (cell, sample) within the level is read once per shape",
            ),
            ComplexityStep("synthesis", "O(M |Q_i| |P_i| T)", None, "derived: T rounds per agent"),
        )
    ),
)
def _safety(view, ctx):
    from ..core import DiscreteTime
    from ..core.system.systems import UnknownSystem

    k = knowledge(view)
    X, U = view.sets["X"], view.sets["U"]
    ulo, uhi = np.asarray(U.lo, float), np.asarray(U.hi, float)
    L = np.maximum(np.abs(k.J_lo), np.abs(k.J_hi))
    opts = ctx.budget.options
    agents = _network(DiscreteTimeSystem(lambda x, u, w: view.simulate(x, u), X, U), k)
    order = np.concatenate(agents.state_index)
    F_y = agents.disturbance_coupling.F_y
    groups = [  # what every agent has: states, inputs, states of others that act on it
        (s, u, np.sort(order[np.flatnonzero(F_y[a : a + p.n_w].any(axis=0))]))
        for s, u, p, a in zip(
            agents.state_index,
            agents.input_index,
            agents.components,
            np.cumsum([0, *agents.sizes["n_w"]]),
        )
    ]
    n_inputs = int(opts.get("input_cells", 5))

    def cells_of(states):
        return int(opts.get("agent_cells", ctx.budget.cells * (4 if len(states) == 1 else 1)))

    def cost(design):
        """Runs of all agents with ``design`` = samples per cell and per neighbouring state."""
        m, c = design
        return sum(
            cells_of(s) ** len(s) * (m ** len(s) * c ** len(w) + 1) * n_inputs ** len(u)
            for s, u, w in groups
        )

    wanted = int(opts.get("agent_samples", 3)), int(opts.get("coupling_samples", 5))
    # under a sample limit: the design with the most samples that fits, not finer than wanted
    designs = [(m, c) for m in range(wanted[0], 0, -1) for c in range(wanted[1], 0, -1)]
    per_cell, per_neighbour = ctx.fit_design(cost, sorted(designs, key=cost, reverse=True))
    try:
        net = build_network_model(
            agents,
            [
                input_points(Box(ulo[u], uhi[u]), n_inputs) if len(u) else np.empty((1, 0))
                for _, u, _ in groups
            ],
            [cells_of(s) for s, _, _ in groups],
            [L[np.ix_(s, s)] for s, _, _ in groups],
            [L[np.ix_(s, w)] for s, _, w in groups],
            samples=per_cell,
            coupling_samples=per_neighbour,
        )
    except ValueError as e:
        raise NotApplicable(str(e)) from None
    models = net.models
    ctrl = net.safety(view.spec.sets["safe"])
    metrics = {
        "n_samples": sum(m.n_simulations for m in models),
        "representation_size": ctrl.n_winning,
        "n_abstract_states": sum(m.n_states for m in models),
        "n_abstract_inputs": max(m.n_inputs for m in models),
        "n_transitions": sum(int(np.sum(m.successor >= 0)) for m in models),
        "precision_eps": net.eps_agent,
    }
    notes = (
        f"{net.n_agents} agents; precision of one agent at most {net.eps_agent:.3g}, of the whole "
        f"state {net.eps:.3g} (Euclidean); the counts of states and transitions are sums over the "
        "agents, not the size of the product",
    )

    def rec():
        if net.n_agents > MAX_PRODUCT_AGENTS or max(len(g[0]) for g in groups) > 1:
            return NoRecord(
                "one_model_per_agent",
                f"{net.n_agents} symbolic models, one per agent; their product is not built",
            )
        pairs = math.prod(m.n_states * m.n_inputs for m in models)
        if pairs > MAX_PRODUCT_PAIRS:
            return NoRecord(
                "one_model_per_agent",
                f"the product of the models has {pairs} pairs of state and input",
            )
        time = view.time if view.time is not None else DiscreteTime()
        return net.as_abstraction(UnknownSystem(X, U, time=time), MAX_PRODUCT_PAIRS)

    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "winning cells of all agents", notes, record=rec
    )
