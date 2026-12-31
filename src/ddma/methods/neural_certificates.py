"""Safety functions that are neural networks: a search by training, and a proof that does not
trust the training ([wooding2026kinductive]; [edwards2024fossil]).

A system :math:`x^+ = f(x)` is to stay out of a set :math:`X_U` when it starts in :math:`X_I`.
A function :math:`V` that is at most 0 on :math:`X_I`, positive on :math:`X_U` and never gets
above 0 along a step proves it. Here :math:`V` is a small neural network
(:class:`CertificateNetwork`). :func:`find_barrier` repeats two steps, as in the sources ("CEGIS"):

1. *train* :math:`V` on sampled states until the conditions hold there;
2. *prove* the conditions for every state (:func:`ddma.numerics.inequalities.prove_nonpositive`, in
   place of the solvers Z3 and dReal of the sources). If a state is found where one fails, it is
   added to the samples together with some neighbours.

Several steps at once. [wooding2026kinductive], Prop. 6, lets :math:`V` grow for some steps
(:math:`k`-induction, after Anand et al. 2021): on :math:`\\{V \\le (k-1) \\varepsilon\\}` by at
most :math:`\\varepsilon` per step, if after :math:`k` steps from :math:`\\{V \\le 0\\}` it is not
above its first value. :func:`check_k_inductive` proves these conditions, or the weaker ones that
the proof needs (theory register R-0337).

*Runs that leave the state set.* The source takes :math:`f : X \\to X`. If a step can leave
:math:`X`, nothing is known from then on. ddma asks for this condition too, or, with
``leaves=True``, says in the guarantee that it only speaks about the time before.

The dynamics must be written with NumPy operations that :mod:`ddma.numerics.taylor` knows. A failed
search says nothing about the system.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core import (
    Assumption,
    Box,
    Certificate,
    CertificateNotProven,
    Citation,
    DiscreteTimeSystem,
    ExpressionFeedback,
    ExpressionFunction,
    Guarantee,
    ModelContainment,
    SpecificationSatisfied,
    barrier_decrease,
    check_certificate,
)
from ..core.certificate.expression_check import _step
from ..core.system.timedomain import is_discrete_time
from ..numerics.inequalities import prove_nonpositive
from ..numerics.taylor import EnclosureError, TaylorModel

__all__ = [
    "CertificateNetwork",
    "ClippedFeedback",
    "KInductiveCertificate",
    "SystemFromRun",
    "check_k_inductive",
    "best_feedback",
    "find_barrier",
    "find_safe_set",
    "linear_feedback",
    "system_from_run",
]

RESULT = "R-0337"

#: activation functions: the function and its derivative
_ACTIVATIONS = {
    "sin": (np.sin, np.cos),
    "cos": (np.cos, lambda y: -np.sin(y)),
    "tanh": (np.tanh, lambda y: 1.0 - np.tanh(y) ** 2),
    "square": (np.square, lambda y: 2.0 * y),
    "relu": (lambda y: np.maximum(y, 0.0), lambda y: (y > 0).astype(float)),
}


class CertificateNetwork(ExpressionFunction):
    """A feed-forward network with one output,
    :math:`V(x) = W_L \\sigma(\\cdots \\sigma(W_1 x + b_1) \\cdots) + b_L`, as a function for
    :func:`~ddma.core.check_certificate`.

    ``weights``, ``biases``: per layer, the last one is the output. ``activations``: per hidden
    layer a name (``"sin"``, ``"cos"``, ``"tanh"``, ``"square"``, ``"relu"``) or one name per
    neuron, as in [wooding2026kinductive], Sec. 6.1, where two neurons use sine and two cosine."""

    def __init__(self, weights: Sequence, biases: Sequence, activations: Sequence):
        W = [np.atleast_2d(np.asarray(a, float)) for a in weights]
        b = [np.asarray(a, float).reshape(-1) for a in biases]
        if len(W) != len(b) or len(activations) != len(W) - 1:
            raise ValueError("give weights and biases per layer, activations per hidden layer")
        for i, (M, c) in enumerate(zip(W, b)):
            if len(M) != len(c) or (i and M.shape[1] != len(W[i - 1])):
                raise ValueError(f"layer {i}: shapes {M.shape} and {c.shape} do not fit")
        if len(b[-1]) != 1:
            raise ValueError("a certificate function has one output")
        kinds = []
        for a, c in zip(activations, b):
            a = (a,) * len(c) if isinstance(a, str) else tuple(a)
            if len(a) != len(c) or set(a) - set(_ACTIVATIONS):
                raise ValueError(f"activations are names of {tuple(_ACTIVATIONS)}, one per neuron")
            kinds.append(a)
        object.__setattr__(self, "weights", W)
        object.__setattr__(self, "biases", b)
        object.__setattr__(self, "activations", tuple(kinds))
        super().__init__(self._values, W[0].shape[1])

    def _values(self, z):
        y = z
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            y = y @ W.T + b
            if i < len(self.activations):
                kinds = self.activations[i]
                if len(set(kinds)) == 1:
                    y = _ACTIVATIONS[kinds[0]][0](y)
                else:
                    y = np.stack([_ACTIVATIONS[a][0](y[:, j]) for j, a in enumerate(kinds)], axis=1)
        return y

    @property
    def n_parameters(self) -> int:
        """Number of weights and biases."""
        return sum(W.size + b.size for W, b in zip(self.weights, self.biases))

    def shifted(self, c: float) -> CertificateNetwork:
        """The network :math:`V + c`."""
        return CertificateNetwork(
            self.weights, [*self.biases[:-1], self.biases[-1] + c], self.activations
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "certificate_network",
            "weights": [W.tolist() for W in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "activations": [list(a) for a in self.activations],
        }

    @classmethod
    def from_dict(cls, d) -> CertificateNetwork:
        """The network of :meth:`to_dict`."""
        return cls(d["weights"], d["biases"], d["activations"])

    def __repr__(self) -> str:
        sizes = " x ".join(str(W.shape[1]) for W in self.weights)
        return f"CertificateNetwork({sizes} x 1, {self.n_parameters} parameters)"


# --------------------------------------------------------------------- several steps at once


@dataclass(frozen=True, eq=False)
class KInductiveCertificate:
    """A proven function for ``k`` steps at once (:func:`check_k_inductive`).

    ``slacks``: per condition a proven lower bound of the room. ``leaves``: steps out of the state
    set were allowed, so the guarantee ends there. ``conditions``: ``"printed"`` or ``"needed"``."""

    system: DiscreteTimeSystem
    V: ExpressionFunction
    k: int
    epsilon: float
    start: Box
    avoid: Box
    slacks: dict
    leaves: bool
    conditions: str
    note: str = ""

    @property
    def level(self) -> float:
        """The level :math:`(k - 1) \\varepsilon` that no run crosses."""
        return (self.k - 1) * self.epsilon

    def safety(self) -> Guarantee:
        """No run from ``start`` enters ``avoid`` (with ``leaves``: while in the state set)."""
        model = getattr(self.system, "guarantee", None)
        inside = ()
        if self.leaves:
            inside = (
                Assumption(
                    "stays_in_state_set",
                    "the run has not left the state set; nothing is said about the time after "
                    "its first step outside",
                    certified=False,
                ),
            )
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=inside,
            sources=(Citation("wooding2026kinductive", "Prop. 6, Thm. 7"),),
            results=(RESULT,),
            depends_on=(model,) if isinstance(model, Guarantee) else (),
            note=f"V <= {self.level:g} along every run, checked over {self.k} steps; {self.note}",
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "k_inductive_certificate",
            "V": self.V.to_dict(),
            "k": self.k,
            "epsilon": self.epsilon,
            "start": self.start.to_dict(),
            "avoid": self.avoid.to_dict(),
            "slacks": dict(self.slacks),
            "leaves": self.leaves,
            "conditions": self.conditions,
            "note": self.note,
        }


def _without_input(system) -> tuple:
    """The step of a system without inputs and disturbances, and the box of its states."""
    if getattr(system, "n_u", 0) or getattr(system, "n_w", 0):
        raise ValueError("close the loop first: a system without inputs and disturbances is needed")
    if not isinstance(system.state_space, Box):
        raise TypeError("the state set must be a box")
    if not is_discrete_time(system):
        raise TypeError("a system in discrete time is needed")

    def f(x):
        none = np.zeros((len(x), 0))
        return _step(system, x, none, none)

    return f, system.state_space


def check_k_inductive(
    system,
    V: ExpressionFunction,
    k: int,
    epsilon: float,
    start: Box,
    avoid: Box,
    *,
    conditions: str = "needed",
    leaves: bool = False,
    max_pieces: int = 200_000,
) -> KInductiveCertificate:
    """Prove that no run from ``start`` enters ``avoid``, with a function that may grow for
    ``k - 1`` steps; raise :class:`~ddma.core.CertificateNotProven` otherwise.

    With :math:`r = (k - 1) \\varepsilon`, always: ``"start"``, :math:`V \\le 0` on ``start``, and
    ``"avoid"``, :math:`V > r` on ``avoid`` (both inside the state set :math:`X`).

    ``conditions="printed"`` ([wooding2026kinductive], (9c), (9d)): ``"one step"``,
    :math:`V(f(x)) \\le V(x) + \\varepsilon` where :math:`V(x) \\le r`; ``"k steps"``,
    :math:`V(f^k(x)) \\le V(x)` where :math:`V(x) \\le 0`; at every such :math:`x \\in X`, also when
    the steps leave :math:`X`. If the system can rest at a state with :math:`V \\le 0`, the last
    one is an equality there and can't be proven.

    ``conditions="needed"``: from every :math:`x \\in X` with :math:`V(x) \\le 0`,
    :math:`V(f^j(x)) \\le r` for :math:`j < k` (``"on the way"``) and :math:`V(f^k(x)) \\le 0`
    (``"k steps"``). The printed conditions imply these. With ``leaves`` they are asked only as long
    as the steps stay in :math:`X`.

    ``leaves=False`` adds ``"stays"``: the :math:`k` steps from :math:`V \\le 0` do not leave
    :math:`X`. (R-0337.)"""
    f, X = _without_input(system)
    k, eps = int(k), float(epsilon)
    if k < 1 or not eps >= 0:
        raise ValueError("k must be at least 1 and epsilon at least 0")
    if conditions not in ("printed", "needed"):
        raise ValueError("conditions are 'printed' or 'needed'")
    for name, S in (("start", start), ("avoid", avoid)):
        if not (isinstance(S, Box) and np.all(S.lo >= X.lo) and np.all(S.hi <= X.hi)):
            raise ValueError(f"{name} must be a box inside the state set")
    r = (k - 1) * eps
    slacks, pieces = {}, 0

    def prove(name, goals, box, when=None):
        nonlocal pieces
        p = prove_nonpositive(goals, box.lo, box.hi, when=when, max_pieces=max_pieces)
        pieces += p.pieces
        slacks[name] = float(np.min(p.slacks))
        if p.proven:
            return
        found = None
        if p.point is not None:
            found = {"condition": name, "state": p.point, "successor": f(p.point[None])[0]}
        what = "it fails at a state that was found" if found else "no failing state was found"
        raise CertificateNotProven(f"not proven: {name}; {what}", dict(slacks), found)

    def after(x, j, step=f):
        for _ in range(j):
            x = step(x)
        return x

    def outside(x):  # positive outside the state set
        rows = np.hstack([x - X.hi, X.lo - x])
        out = rows[:, 0]
        for i in range(1, 2 * X.dim):
            out = np.maximum(out, rows[:, i])
        return out

    def onward(x):  # one step; states outside X are kept, so that they do not overflow. They are
        # not asked about, or "stays" has been refuted before
        if isinstance(x, np.ndarray):
            return np.where((outside(x) > 0)[:, None], x, f(x))
        return f(x)

    prove("start", V, start)
    more = r + 1e-12 * max(1.0, r)  # strictly above r
    prove("avoid", lambda x: more - V(x), avoid)
    if not leaves:
        for j in range(1, k + 1):

            def rows(x, j=j):
                y = after(x, j, onward)
                return np.hstack([y - X.hi, X.lo - y])

            prove(f"stays, step {j}", rows, X, V)
    if conditions == "printed":
        prove("one step", lambda x: V(f(x)) - V(x) - eps, X, lambda x: V(x) - r)

        def longer(x):
            out = V(after(x, k)) - V(x)
            if isinstance(x, np.ndarray):  # an overflow where V > 0 is not asked about
                out = np.where(np.isnan(out) & (V(x) > 0), -np.inf, out)
            return out

        prove("k steps", longer, X, V)
    else:

        def way(j):
            def region(x):
                out = V(x)
                if leaves:
                    for _ in range(j):
                        try:
                            x = onward(x)
                            far = outside(x)
                        except EnclosureError:
                            break  # fewer conditions, so more states are looked at
                        if isinstance(far, TaylorModel) and not np.all(np.isfinite(far.range())):
                            break
                        out = np.maximum(out, far)
                return out

            return region

        for j in range(1, k + 1):
            limit, name = (0.0, "k steps") if j == k else (r, f"on the way, step {j}")
            prove(name, lambda x, j=j, limit=limit: V(after(x, j, onward)) - limit, X, way(j))
    note = f"{pieces} boxes, enclosures by affine functions; rounding is not directed"
    return KInductiveCertificate(
        system, V, k, eps, start, avoid, slacks, bool(leaves), conditions, note
    )


# ------------------------------------------------------------------------------ the search


def _random_network(n, hidden, activations, rng) -> CertificateNetwork:
    """Weights drawn uniformly, with bound 1 / sqrt(inputs of the layer)."""
    sizes = [n, *hidden, 1]
    W = [rng.uniform(-1, 1, (b, a)) / math.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
    b = [rng.uniform(-1, 1, m) / math.sqrt(a) for a, m in zip(sizes[:-1], sizes[1:])]
    return CertificateNetwork(W, b, activations)


def _forward(P, kinds, x) -> tuple:
    """The values and what the backward pass needs."""
    y, tape = x, []
    for i in range(len(kinds) + 1):
        inner = y @ P[2 * i].T + P[2 * i + 1]
        tape.append((y, inner))
        if i < len(kinds):
            y = np.empty_like(inner)
            for name in set(kinds[i]):
                at = [j for j, a in enumerate(kinds[i]) if a == name]
                y[:, at] = _ACTIVATIONS[name][0](inner[:, at])
    return inner[:, 0], tape


def _backward(P, kinds, tape, g) -> list:
    """The gradient of ``sum(g * V)`` in the weights and biases."""
    out, G = [None] * len(P), g[:, None]
    for i in range(len(kinds), -1, -1):
        y, _ = tape[i]
        out[2 * i], out[2 * i + 1] = G.T @ y, G.sum(axis=0)
        if i:
            G = G @ P[2 * i]
            inner = tape[i - 1][1]
            for name in set(kinds[i - 1]):
                at = [j for j, a in enumerate(kinds[i - 1]) if a == name]
                G[:, at] *= _ACTIVATIONS[name][1](inner[:, at])
    return out


@dataclass
class _Samples:
    """Sampled states with their next ``k`` states; ``inside`` (k, N): all steps so far stayed."""

    x: np.ndarray
    after: list = field(default_factory=list)
    inside: list = field(default_factory=list)


def _train(V, data, first, bad, before, *, k, eps, printed, leaves, margin, steps, rate, stop=20):
    """Adam on the sum of the mean violations; ends early once nothing is violated.

    The source's loss, its (10), asks for the last two conditions at every sample. Here they count
    only at samples where they are asked, or nearly so: each is multiplied with how far
    :math:`V(x)` is below the level in question. The first two conditions count five times: without
    this the training often stops at a :math:`V` that is slightly negative everywhere."""
    kinds = V.activations
    P = [p.copy() for pair in zip(V.weights, V.biases) for p in pair]
    M, S = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    r = (k - 1) * eps
    parts = [data.x, *data.after, first, np.vstack([bad, before])]
    above = np.r_[np.full(len(bad), r), np.zeros(len(before))]
    Z = np.vstack(parts)
    ends = np.cumsum([0, *map(len, parts)])
    cut = [slice(a, b) for a, b in zip(ends[:-1], ends[1:])]
    calm = 0
    for it in range(int(steps)):
        v, tape = _forward(P, kinds, Z)
        g = np.zeros_like(v)
        at_x, starts, avoids = v[cut[0]], cut[k + 1], cut[k + 2]
        a = v[starts] + margin
        g[starts] += 5.0 * (a > 0) / max(1, int(np.count_nonzero(a > 0)))
        b = above + margin - v[avoids]
        g[avoids] -= 5.0 * (b > 0) / max(1, int(np.count_nonzero(b > 0)))
        worst = max(float(a.max()), float(b.max()))
        low = np.maximum(margin - at_x, 0.0)  # positive in and near {V <= 0}
        for j in range(1, k + 1):
            y = v[cut[j]]
            if printed:
                if j not in (1, k):
                    continue
                up, near = (eps, r) if j == 1 and k > 1 else (0.0, 0.0)
                push = np.maximum(near + margin - at_x, 0.0)  # positive where it is asked
                c = np.maximum(y - at_x - up + 0.1 * margin, 0.0)
                count = max(1, int(np.count_nonzero((c > 0) & (push > 0))))
                both, one = (c > 0) * push / margin / count, c * (push > 0) / margin / count
                g[cut[j]] += both
                g[cut[0]] -= both + one
                worst = max(worst, float(np.max(np.where(push > margin, c, 0.0))))
                continue
            c = np.maximum(y - (r if j < k else 0.0) + 0.5 * margin, 0.0)
            ok = data.inside[j - 1]
            c = np.where(ok, c, 0.0 if leaves else 1.0)
            count = max(1, int(np.count_nonzero((c > 0) & (low > 0))))
            g[cut[j]] += np.where(ok, low, 0.0) * (c > 0) / margin / count
            g[cut[0]] -= c * (low > 0) / margin / count
            worst = max(worst, float(np.max(np.where(low > margin, c, 0.0))))
        calm = calm + 1 if worst <= 0 else 0
        if calm >= stop:
            break
        eta = rate * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / steps)))
        for p, m, s, d in zip(P, M, S, _backward(P, kinds, tape, g)):
            m += 0.1 * (d - m)
            s += 0.001 * (d * d - s)
            c1, c2 = 1 - 0.9 ** (it + 1), 1 - 0.999 ** (it + 1)
            p -= eta * (m / c1) / (np.sqrt(s / c2) + 1e-8)
    return CertificateNetwork(P[0::2], P[1::2], kinds)


def find_barrier(
    system,
    start: Box,
    avoid: Box,
    *,
    rng: np.random.Generator,
    controller=None,
    k: int = 1,
    epsilon: float = 0.1,
    hidden: Sequence[int] = (8,),
    activations="tanh",
    conditions: str = "needed",
    leaves: bool = False,
    samples: int = 1000,
    steps: int = 1000,
    rate: float = 0.05,
    rounds: int = 20,
    margin: float = 0.1,
    max_pieces: int = 200_000,
    network: CertificateNetwork | None = None,
) -> Certificate | KInductiveCertificate:
    """Search a network that separates ``start`` from ``avoid`` and prove it for every state.

    ``k=1`` without ``leaves``: an ordinary :class:`~ddma.core.Certificate` with the level 0; the
    system may have a disturbance, and an input if a ``controller`` closes the loop (or it is free:
    then every input is allowed for). Else a :class:`KInductiveCertificate`, for a system without
    either; ``epsilon``, ``conditions`` and ``leaves`` as in :func:`check_k_inductive`.

    ``hidden``, ``activations``: widths and activations of the hidden layers. ``samples`` states,
    ``steps`` steps of Adam with the step size ``rate`` per round (halved after the first round, as
    in the source), at most ``rounds`` rounds. ``margin``: by how much the samples should satisfy
    the conditions. ``network``: where the training starts. The training is also told what
    follows for every such function: :math:`V \\le 0` along simulated runs from ``start`` after
    0, k, 2k, ... steps, and :math:`V > 0` at sampled states from which a run enters ``avoid``.

    Raises :class:`~ddma.core.CertificateNotProven` when no round succeeds. That says nothing about
    the system."""
    X = system.state_space
    if not isinstance(X, Box):
        raise TypeError("the state set must be a box")
    simple = k == 1 and not leaves and conditions == "needed"
    if not simple and controller is not None:
        raise ValueError("several steps at once need a system with the controller built in")
    n_u, n_w = int(getattr(system, "n_u", 0) or 0), int(getattr(system, "n_w", 0) or 0)

    def draw(S, count):  # a fifth of the coordinates at the ends
        if not isinstance(S, Box):
            return np.asarray(S.sample(rng, count), float)
        u = rng.random((count, S.dim))
        side = rng.random((count, S.dim))
        u = np.where(side < 0.1, 0.0, np.where(side > 0.9, 1.0, u))
        return S.lo + (S.hi - S.lo) * u

    def one_step(y) -> tuple:
        if controller is not None:
            u = controller.answer(y, np.zeros((len(y), 0)))
        else:
            u = draw(system.input_space, len(y)) if n_u else np.zeros((len(y), 0))
        w = draw(system.disturbance.support, len(y)) if n_w else np.zeros((len(y), 0))
        with np.errstate(all="ignore"):
            y = np.asarray(_step(system, y, u, w), float)
        ok = np.all((y >= X.lo) & (y <= X.hi), axis=1)
        return np.clip(np.nan_to_num(y), X.lo - (X.hi - X.lo), X.hi + (X.hi - X.lo)), ok

    def follow(x) -> _Samples:
        out, y, ok = _Samples(x), x, np.ones(len(x), bool)
        for _ in range(k):
            y, stayed = one_step(y)
            ok = ok & stayed
            out.after.append(y)
            out.inside.append(ok)
        return out

    def follow_runs(x, length=60) -> tuple:
        """The states of runs from ``x`` after 0, k, 2k, ... steps, and which of ``x`` get into
        ``avoid``, both while the runs stay in the state set."""
        y, ok, hit, seen = x, np.ones(len(x), bool), np.zeros(len(x), bool), [x]
        for t in range(1, length + 1):
            y, stayed = one_step(y)
            ok &= stayed
            hit |= ok & avoid.contains(y)
            if t % k == 0 and ok.any():
                seen.append(y[ok])
        return np.vstack(seen), hit

    if isinstance(activations, str):
        activations = [activations] * len(hidden)
    V = network or _random_network(X.dim, hidden, activations, rng)
    x = draw(X, samples)
    first, bad = draw(start, max(200, samples // 4)), draw(avoid, max(200, samples // 4))
    # what every such V must satisfy: V <= 0 along runs from the start, V > 0 before the unsafe set
    seen, _ = follow_runs(first)
    first = np.vstack([first, seen[rng.permutation(len(seen))[: 2 * len(first)]]])
    wide = draw(X, 4 * samples)
    before = wide[follow_runs(wide)[1]][: 2 * len(bad)]
    error = None
    for turn in range(int(rounds)):
        V = _train(
            V, follow(x), first, bad, before, k=k, eps=float(epsilon), margin=margin, steps=steps,
            printed=conditions == "printed", leaves=leaves, rate=rate if turn == 0 else 0.5 * rate,
        )  # fmt: skip
        try:
            if not simple:
                return check_k_inductive(
                    system, V, k, epsilon, start, avoid, conditions=conditions, leaves=leaves,
                    max_pieces=max_pieces,
                )  # fmt: skip
            for S, sign, name in ((start, 1.0, "start"), (avoid, -1.0, "avoid")):
                p = prove_nonpositive(
                    lambda z, s=sign, V=V: s * V(z) + (0.0 if s > 0 else 1e-12), S.lo, S.hi
                )
                if not p.proven:
                    found = None if p.point is None else {"condition": name, "state": p.point}
                    raise CertificateNotProven(f"not proven: {name}", None, found)
            return check_certificate(
                system, V, barrier_decrease(0.0), controller, rule="expressions",
                max_boxes=max_pieces,
            )  # fmt: skip
        except CertificateNotProven as e:
            error = e
        if error.counterexample is not None:
            at, name = error.counterexample["state"], error.counterexample["condition"]
            S = {"start": start, "avoid": avoid}.get(name, X)
            near = at + 0.05 * (X.hi - X.lo) * rng.uniform(-1, 1, (20, X.dim)) * rng.random((20, 1))
            near = np.clip(np.vstack([at, near]), S.lo, S.hi)
            if name == "start":
                first = np.vstack([first, near])
            elif name == "avoid":
                bad = np.vstack([bad, near])
            else:
                x = np.vstack([x, near])
        else:
            x = np.vstack([x, draw(X, samples // 2)])
    raise CertificateNotProven(
        f"no network was found in {rounds} rounds ({error}); this says nothing about the system",
        error.slacks,
        error.counterexample,
    )


# ---------------------------------------------------------------- a set that is never left


class ClippedFeedback(ExpressionFeedback):
    """:math:`u = \\min(\\max(u_0 + K (x - x_0), \\underline u), \\overline u)`, a linear feedback
    cut off a little inside the input box ``U`` (a millionth of its width), because a proof cannot
    decide an input that lies exactly on the border."""

    def __init__(self, K, x0, u0, U: Box):
        K = np.atleast_2d(np.asarray(K, float))
        x0, u0 = np.asarray(x0, float), np.asarray(u0, float)
        little = 1e-6 * (U.hi - U.lo)

        def formula(x):
            return np.minimum(np.maximum((x - x0) @ K.T + u0, U.lo + little), U.hi - little)

        for name, value in (("K", K), ("x0", x0), ("u0", u0), ("U", U)):
            object.__setattr__(self, name, value)
        super().__init__(formula)

    def to_dict(self) -> dict:
        """Plain-data form."""
        numbers = {"K": self.K.tolist(), "x0": self.x0.tolist(), "u0": self.u0.tolist()}
        return {"type": "clipped_feedback", **numbers, "U": self.U.to_dict()}


def linear_feedback(system, x0=None, weights: Sequence[float] = (0.01, 0.1, 1.0, 10.0)) -> list:
    """Proposals for :class:`ClippedFeedback` around ``x0`` (default the middle of the state set):
    the best input there, and the quadratic regulator of the slopes at this point, one per weight of
    the input. Only a search: nothing is proven."""
    X, U = system.state_space, system.input_space
    x0 = 0.5 * (X.lo + X.hi) if x0 is None else np.asarray(x0, float)
    sx, su = 0.5 * (X.hi - X.lo), 0.5 * (U.hi - U.lo)
    n, m = X.dim, U.dim
    w = np.zeros((1, int(system.n_w or 0)))
    if system.n_w:
        w += _middle(system)

    def f(x, u):
        return np.asarray(_step(system, x[None], u[None], w), float)[0]

    u0 = 0.5 * (U.lo + U.hi)
    h = 1e-4
    for _ in range(20):  # the input that keeps x0 best, in the limits
        ends = [(f(x0, u0 + h * e), f(x0, u0 - h * e)) for e in np.diag(su)]
        B = np.column_stack([(up - down) / (2 * h) for up, down in ends])
        step = np.linalg.lstsq(B / sx[:, None], (x0 - f(x0, u0)) / sx, rcond=None)[0]
        u0 = np.clip(u0 + su * step, U.lo + 0.05 * su, U.hi - 0.05 * su)
    A = np.column_stack([(f(x0 + h * e, u0) - f(x0 - h * e, u0)) / (2 * h) for e in np.diag(sx)])
    A = A / sx[:, None]
    B = B / sx[:, None]  # both in units of the half-widths
    out = []
    for weight in weights:
        P = np.eye(n)
        for _ in range(500):
            G = np.linalg.solve(weight * np.eye(m) + B.T @ P @ B, B.T @ P @ A)
            P = np.eye(n) + A.T @ P @ (A - B @ G)
            P = 0.5 * (P + P.T)
            if not np.all(np.isfinite(P)) or np.max(np.abs(P)) > 1e12:
                break
        else:
            out.append(ClippedFeedback(-(su[:, None] * G) / sx, x0, u0, U))
    return out


def best_feedback(system, rng: np.random.Generator, *, points: int = 1000, horizon: int = 60):
    """Of the proposals of :func:`linear_feedback` the one that keeps the largest share of simulated
    runs in the state set."""
    X = system.state_space
    x = X.sample(rng, int(points))
    best, most = None, -1.0
    for feedback in linear_feedback(system):
        y, ok = x, np.ones(len(x), bool)
        for _ in range(int(horizon)):
            w = np.zeros((len(y), 0))
            if system.n_w:
                w = np.asarray(system.disturbance.support.sample(rng, len(y)), float)
            with np.errstate(all="ignore"):
                y = np.asarray(_step(system, y, feedback.answer(y), w), float)
            ok &= np.all((y >= X.lo) & (y <= X.hi), axis=1)
            y = np.clip(np.nan_to_num(y), X.lo, X.hi)
        if ok.mean() > most:
            best, most = feedback, float(ok.mean())
    if best is None:
        raise CertificateNotProven("no linear feedback was found")
    return best


def _middle(system) -> np.ndarray:
    W = system.disturbance.support
    W = W if isinstance(W, Box) else W.box_hull()
    return 0.5 * (W.lo + W.hi)


def find_safe_set(
    system,
    controller=None,
    *,
    rng: np.random.Generator,
    hidden: Sequence[int] = (16,),
    horizon: int = 60,
    decays: Sequence[float] = (0.98, 0.995),
    points: int = 4000,
    iterations: int = 4000,
    proofs: int = 8,
    max_pieces: int = 100_000,
) -> Certificate:
    """A set inside the state set that is never left, as :math:`\\{V \\le \\ell\\}` of a network,
    for a system with a ``controller`` (None: without input).

    The network is not trained on conditions but on numbers, which is easier. Let :math:`g(x)` be
    a distance from a point where runs settle, 1 on the border of the state set. Along the run
    :math:`x_0, x_1, \\dots` from :math:`x` take

    .. math:: W(x) = \\max_t \\; \\gamma^{-t} g(x_t), \\qquad \\text{so} \\quad
              W(f(x)) \\le \\gamma W(x), \\quad W \\ge g,

    and :math:`W \\le 1` is a set that is never left ([so2024train], Sec. III-A, Thm. 1, in
    continuous time; the step with :math:`\\gamma` is elementary). The network imitates :math:`W`
    on simulated runs of ``horizon`` steps, once for each :math:`\\gamma` of ``decays``; a
    disturbance is drawn at random. Of 60 levels those that fail at a sampled state are dropped, and
    the largest of the others that the check proves is taken (at most ``proofs`` tries per
    network). Of the networks the one whose set holds most of the ``points`` wins. The check uses
    nothing of all this."""
    from .neural_network import fit_network

    X = system.state_space
    if not isinstance(X, Box):
        raise TypeError("the state set must be a box")
    n_w = int(getattr(system, "n_w", 0) or 0)

    def step(y):
        u = np.zeros((len(y), 0)) if controller is None else controller.answer(y)
        w = np.zeros((len(y), 0))
        if n_w:
            w = np.asarray(system.disturbance.support.sample(rng, len(y)), float)
        with np.errstate(all="ignore"):
            return np.asarray(_step(system, y, u, w), float)

    size = X.hi - X.lo
    rest = 0.5 * (X.lo + X.hi)[None]
    for _ in range(int(horizon)):
        rest = np.clip(np.nan_to_num(step(rest)), X.lo + 0.2 * size, X.hi - 0.2 * size)

    def g(y):
        far = np.maximum((y - rest) / (X.hi - rest), (rest - y) / (rest - X.lo))
        return np.nan_to_num(np.max(far, axis=1), nan=2.0, posinf=2.0)

    x = X.sample(rng, int(points))
    runs, y = [g(x)], x
    for _ in range(int(horizon)):
        y = np.clip(np.nan_to_num(step(y), nan=1e9), X.lo - size, X.hi + size)
        runs.append(g(y))
    tries = 5 if n_w else 1
    nexts = np.stack([step(x) for _ in range(tries)])
    stays = np.all((nexts >= X.lo) & (nexts <= X.hi), axis=(0, 2))
    best, most, last = None, 0, None
    for decay in decays:
        W = np.minimum(np.max([r / decay**t for t, r in enumerate(runs)], axis=0), 2.0)
        if not np.any(W <= 1):
            last = last or "no simulated run stays in the state set with this controller"
            continue

        def draw(r, count, W=W):
            i = r.integers(0, len(x), count)
            return x[i], W[i, None]

        net = fit_network(
            None, X.lo, X.hi, hidden, rng=rng, activation="tanh", iterations=int(iterations),
            batch=512, rate=1e-2, draw=draw,
        )  # fmt: skip
        V = CertificateNetwork(net.weights, net.biases, ["tanh"] * len(net.hidden))
        now, then = V(x), np.max([V(y) for y in nexts], axis=0)
        left = int(proofs)
        for level in np.linspace(1.2, float(now.min()), 61)[:-1]:
            inside = now <= level
            count = int(inside.sum())
            if count <= most or left == 0:
                break
            if np.any(then[inside] > level) or not np.all(stays[inside]):
                continue
            left -= 1
            try:
                best = check_certificate(
                    system, V, barrier_decrease(float(level)), controller, rule="expressions",
                    max_boxes=max_pieces,
                )  # fmt: skip
                most = count
                break
            except CertificateNotProven as e:
                last = e
    if best is None:
        last = last or "each level fails at a sampled state"
        raise CertificateNotProven(
            f"no level was proven ({last}); this says nothing about the system"
        )
    return best


# ------------------------------------------------------------------------- a model from one run


@dataclass(frozen=True, eq=False)
class SystemFromRun(DiscreteTimeSystem):
    """:math:`x^+ = A D(x)` with :math:`A` computed from one recorded run (:func:`system_from_run`).

    ``matrix``: :math:`A`; ``condition``: how much a relative error of the data can grow in it."""

    matrix: np.ndarray | None = None
    condition: float = math.nan

    @property
    def guarantee(self) -> Guarantee:
        """What every statement about this system rests on."""
        return Guarantee(
            ModelContainment(),
            assumptions=(
                Assumption(
                    "exact_data",
                    "the run was recorded without any error and the true dynamics are a "
                    "combination of the given terms; the rounding of the recorded numbers, "
                    f"enlarged up to {self.condition:.0e} times, is not counted",
                    certified=False,
                ),
            ),
            sources=(Citation("wooding2026kinductive", "Lemma 2"),),
            results=(RESULT,),
        )


def system_from_run(run, terms, state_space: Box) -> SystemFromRun:
    """The system :math:`x^+ = A D(x)` from one run without noise ([wooding2026kinductive],
    Lemma 2).

    ``run``: the states :math:`x_0, \\dots, x_T`, rows. ``terms``: :math:`D`, from rows of states to
    rows of the terms that may occur, in NumPy. The rows :math:`D(x_0), \\dots, D(x_{T-1})` must
    have full rank; then :math:`A` is the only matrix that fits."""
    run = np.atleast_2d(np.asarray(run, float))
    D = np.asarray(terms(run[:-1]), float)
    scale = np.linalg.norm(D, axis=0)
    if len(D) < D.shape[1] or np.any(scale == 0) or np.linalg.matrix_rank(D / scale) < D.shape[1]:
        raise ValueError("the terms on the run do not have full rank: record a longer or other run")
    A = np.linalg.lstsq(D / scale, run[1:], rcond=None)[0].T / scale
    miss = float(np.max(np.abs(D @ A.T - run[1:])))
    if miss > 1e-9 * (1 + float(np.max(np.abs(run)))):
        raise ValueError(f"no combination of the terms fits the run (off by {miss:.1e})")
    return SystemFromRun(
        lambda x, u, w: terms(x) @ A.T,
        state_space,
        Box(np.zeros(0), np.zeros(0)),
        matrix=A,
        condition=float(np.linalg.cond(D)),
        name="model from one run",
    )
