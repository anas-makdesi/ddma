"""What happens at one instant in a network: in which order the outputs are computed, and the
network of linear parts as one linear system (R-0376).

A part whose output depends directly on its input (:class:`~ddma.core.DirectOutput`), such as a PI
controller, passes a reading on within the same instant. Output :math:`j` *needs* output
:math:`l` at the same instant when :math:`y_j` depends directly on an input that a coupling
computes from :math:`y_l`. When these needs contain no loop, the outputs can be computed one after
the other, and the result is unique (Broman et al. 2013, Sec. 3.1.1, Algorithm 1 and Lemma 1).
A loop is refused: :func:`evaluation_order` names the parts in it.
"""

from __future__ import annotations

import numpy as np

from ..system.exponential import linear_flow
from ..system.statespace import LinearSystem, _FeedthroughOutput, _LinearOutput
from ..system.systems import DirectOutput, identity_output

__all__ = ["evaluation_order"]


def is_direct(part) -> bool:
    """Whether the output of ``part`` depends directly on its input."""
    return isinstance(getattr(part, "output_map", None), DirectOutput)


def direct_links(parts, names, n_u, n_ys) -> np.ndarray:
    """(outputs, inputs), side by side for all parts: where an output depends directly on an
    input of its own part."""
    out = np.zeros((sum(n_ys), sum(n_u)), bool)
    row = col = 0
    for part, name, m, p in zip(parts, names, n_u, n_ys):
        if is_direct(part):
            d = part.output_map.depends
            if d is not None and d.shape != (p, m):
                raise ValueError(
                    f"part {name!r}: depends must have one row per output and one column per "
                    f"input, {(p, m)}, got {d.shape}"
                )
            out[row : row + p, col : col + m] = True if d is None else d
        row, col = row + p, col + m
    return out


def evaluation_order(waits, direct, reads, owner, names) -> tuple:
    """The outputs ``waits`` (n_y, those of parts with a direct link) in the order in which they can
    be computed: a tuple of index arrays, each of which needs only other outputs and those of
    earlier arrays.

    ``direct`` (n_y, n_u): where an output depends directly on an input; ``reads`` (n_u, n_y):
    where an input is computed from an output; ``owner``: the part of each output. Raises
    ValueError for a loop."""
    needs = (np.asarray(direct, int) @ np.asarray(reads, int)) > 0  # (n_y, n_y)
    left = np.array(waits, bool)
    order = []
    while left.any():
        ready = left & ~np.any(needs[:, left], axis=1)
        if not ready.any():
            raise ValueError(_loop_message(needs, left, owner, names))
        order.append(np.flatnonzero(ready))
        left = left & ~ready
    return tuple(order)


def _loop_message(needs, left, owner, names) -> str:
    """The parts of one loop, in the order in which the signal runs."""
    at, path = int(np.flatnonzero(left)[0]), []
    while at not in path:  # every output that is left needs another one that is left
        path.append(at)
        at = int(np.flatnonzero(needs[at] & left)[0])
    loop = [int(owner[j]) for j in path[path.index(at) :]][::-1]
    loop = [a for i, a in enumerate(loop) if i == 0 or a != loop[i - 1]]
    if len(loop) > 1 and loop[0] == loop[-1]:
        loop.pop()
    first = loop.index(min(loop))
    loop = [names[i] for i in loop[first:] + loop[:first]]
    chain = " -> ".join(repr(a) for a in [*loop, loop[0]])
    who = (
        f"part {loop[0]!r} needs its own output"
        if len(loop) == 1
        else f"the parts {', '.join(map(repr, loop))} need each other's outputs"
    )
    return (
        f"{who} at the same instant ({chain}): their outputs depend directly on their inputs, and "
        "ddma does not solve such a loop. Put a delay of one step into it if the real parts do not "
        "react at once, or write these parts as one system. If one of the links does not exist, "
        "say so with depends= of DirectOutput or reads= of Coupling"
    )


# ------------------------------------------------------------------- networks of linear parts


def is_linear(part) -> bool:
    """Whether ``part`` is a LinearSystem whose output is that of its matrices."""
    return isinstance(part, LinearSystem) and (
        part.output_map is identity_output
        or isinstance(part.output_map, (_LinearOutput, _FeedthroughOutput))
    )


def _blocks(sizes) -> list:
    ends = np.cumsum([0, *sizes])
    return [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]


def _widths(net) -> list:
    """How many numbers the couplings read from each part."""
    return [int(p.n_x) for p in net.components] if net.reads == "state" else net.sizes["n_ys"]


def linear_signals(net, X, V, D, held=None) -> tuple:
    """Outputs and rates of linear parts as linear functions of a vector :math:`q`.

    ``X``: per part the matrix that gives its state from :math:`q`; ``V``, ``D``: the same for the
    external signals; the last entry of :math:`q` is the constant 1. ``held``: per part the matrix
    of its output where this is given (sampled parts between two instants), else None. Returns the
    matrix of all signals that the couplings read and per part that of
    :math:`A x + B u + E w + c` (None where held)."""
    s, parts = net.sizes, net.components
    held = [None] * len(parts) if held is None else held
    rows, cols, wide = _blocks(s["n_ys"]), _blocks(s["n_u"]), _blocks(s["n_w"])
    alpha, beta = net.input_coupling, net.disturbance_coupling
    if net.reads == "state":
        Y = np.vstack(X)
    else:
        Y = np.zeros((sum(s["n_ys"]), V.shape[1]))
        for part, x, h, r in zip(parts, X, held, rows):
            Y[r] = part.C @ x if h is None else h
        for now in net.order:
            U = alpha.F_y @ Y + alpha.F_v @ V
            for part, x, h, r, c in zip(parts, X, held, rows, cols):
                at = now[(now >= r.start) & (now < r.stop)]
                if h is None and len(at):
                    Y[at] = (part.C @ x + part.D @ U[c])[at - r.start]
    U, W = alpha.F_y @ Y + alpha.F_v @ V, beta.F_y @ Y + beta.F_v @ D
    rates = []
    for part, x, h, c, w in zip(parts, X, held, cols, wide):
        rate = None
        if h is None:
            rate = part.A @ x + part.B @ U[c] + part.E @ W[w]
            rate[:, -1] += part.c
        rates.append(rate)
    return Y, rates


def flow_between(net, period: float) -> tuple:
    """``(F, G)``: the states of the continuous-time parts after one period,
    :math:`F x_c + G (y_s, v, d, 1)`, with the outputs :math:`y_s` of the sampled parts and the
    external signals held; exact (matrix exponential). The parts must be linear with linear
    couplings."""
    s, parts = net.sizes, net.components
    n = [0 if i in net.sampled else int(p.n_x) for i, p in enumerate(parts)]
    m = [k if i in net.sampled else 0 for i, k in enumerate(_widths(net))]
    n_c, n_s = sum(n), sum(m)
    q = np.eye(n_c + n_s + s["n_v"] + s["n_d"] + 1)
    at = _blocks([n_c, n_s, s["n_v"], s["n_d"], 1])
    X = [q[at[0]][b] for b in _blocks(n)]
    held = [q[at[1]][b] if i in net.sampled else None for i, b in enumerate(_blocks(m))]
    if net.reads == "state":  # the outputs of the sampled parts are their states
        X = [x if h is None else h for x, h in zip(X, held)]
    _, rates = linear_signals(net, X, q[at[2]], q[at[3]], held)
    R = np.vstack([r for r in rates if r is not None])
    F, _, G = linear_flow(R[:, :n_c], period, c=R[:, n_c:])
    return F, G


def linear_network(net) -> LinearSystem:
    """:meth:`ddma.core.Network.linear_system`."""
    system = net.system
    if isinstance(system, LinearSystem):
        return system
    for part, name in zip(net.components, net.names):
        if not is_linear(part):
            raise TypeError(f"part {name!r} is not a LinearSystem with its own output C x + D u")
    if not all(hasattr(c, "F_y") for c in (net.input_coupling, net.disturbance_coupling)):
        raise TypeError("the couplings must be linear (ddma.core.LinearCoupling)")
    s, n = net.sizes, int(system.n_x)
    q = np.eye(n + s["n_v"] + s["n_d"] + 1)
    x, v, d, one = _blocks([n, s["n_v"], s["n_d"], 1])
    states = [q[i] for i in net.state_index]
    Y, rates = linear_signals(net, states, q[v], q[d])
    if net.sampled:
        F, G = flow_between(net, system.time.period)
        flows = [i for i in range(len(rates)) if i not in net.sampled]
        shown = [Y[r] for i, r in enumerate(_blocks(_widths(net))) if i in net.sampled]
        now = np.vstack([q[net.state_index[i]] for i in flows])
        after = F @ now + G @ np.vstack([*shown, q[v], q[d], q[one]])
        for i, b in zip(flows, _blocks([len(net.state_index[i]) for i in flows])):
            rates[i] = after[b]
    M = np.empty((n, q.shape[1]))
    for i, rate in zip(net.state_index, rates):
        M[i] = rate
    if net.reads == "state":  # then no output has a direct link
        Y = np.vstack([part.C @ z for part, z in zip(net.components, states)])
    shown = getattr(system.output_map, "columns", None)  # None: an output map of the user
    own = shown is not None
    return LinearSystem(
        M[:, x],
        M[:, v],
        system.state_space,
        system.input_space,
        E=M[:, d] if s["n_d"] else None,
        c=M[:, -1],
        C=Y[shown][:, x] if own else None,
        D=Y[shown][:, v] if own else None,
        output_map=None if own else system.output_map,
        output_space=system.output_space,
        disturbance=system.disturbance if s["n_d"] else None,
        initial=system.initial,
        time=system.time,
        name=system.name,
    )
