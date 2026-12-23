"""Small random models of a controlled system, and how far they can be trusted (Delgrange, Nowé
and Pérez 2022, #240, wave 8).

A controller of an unknown random system is replaced by one that sees only a **latent state**
:math:`z = \\phi(x)` from a finite set and picks a latent action :math:`a` with probability
:math:`\\bar\\pi(a \\mid z)`. A finite model with transition probabilities
:math:`\\bar P(z' \\mid z, a)` is built beside it (:mod:`ddma.methods.latent_training` learns
:math:`\\phi, \\bar\\pi` from a given controller). This module holds the model and the checks: how
far a probability computed on the model can be from that of the system under the **same**
controller. Theory page ``R-0121``.

What is proven, and what holds with a confidence only:

- :func:`reach_gap`, :func:`return_gap` and :func:`bisimulation_gap` bound the difference of the
  values, **on average over the states the running system visits in the long run**, from the
  average one-step error :math:`L_P`. They are proven (`delgrange2022distillation`, Sec. 3 and
  appendix); the printed
  constant of the bound for rewards is wrong and corrected here.
- :math:`L_P` itself is unknown. :func:`loss_from_draws` and :func:`loss_from_cycles` bound it from
  runs, **with a confidence level**. The source applies the first one to the steps of a single
  run, which are not independent: that is not covered by its proof, and false in general. The
  second one takes independent restarts instead [own step, R-0121].
- :func:`path_gap` compares the two from the **initial** states, over a number of steps or with
  a discount, for every property of the path of latent states at once [own step, R-0121]. Also
  with a confidence level.

None of these says anything about one single state, and none about another controller. The model,
:math:`\\phi` and :math:`\\bar\\pi` must be fixed before the runs used for a check are drawn.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Assumption, Citation, Guarantee, MarkovTransitions

__all__ = [
    "AverageGap",
    "GapBound",
    "LatentModel",
    "LossBound",
    "bisimulation_gap",
    "estimate_transitions",
    "loss_from_cycles",
    "loss_from_draws",
    "path_gap",
    "reach_gap",
    "return_gap",
    "samples_needed",
]

SOURCE = "delgrange2022distillation"
RESULT = "R-0121"
_DENSE = 2000  # linear systems up to this size are solved directly, larger ones by iteration


# ------------------------------------------------------------------ the model


def _codes(a, n, name):
    a = np.asarray(a)
    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if a.size and (a.min() < 0 or a.max() >= n):
        raise ValueError(f"{name} must lie in 0..{n - 1}")
    return a.astype(np.int64)


def estimate_transitions(z, a, z_next, n_states: int, n_actions: int) -> MarkovTransitions:
    """Frequencies of the observed transitions ``(z, a, z_next)`` as a finite model.

    A pair that was never seen stays where it is with probability 1. That is an arbitrary choice:
    the checks of this module charge such a pair as any other wrong prediction."""
    z, z_next = _codes(z, n_states, "z"), _codes(z_next, n_states, "z_next")
    a = _codes(a, n_actions, "a")
    if not z.size == a.size == z_next.size:
        raise ValueError("z, a and z_next need the same length")
    n_pairs = n_states * n_actions
    pair = z * n_actions + a
    seen = np.bincount(pair, minlength=n_pairs)
    missing = np.flatnonzero(seen == 0)
    key, count = np.unique(
        np.concatenate([pair * n_states + z_next, missing * n_states + missing // n_actions]),
        return_counts=True,
    )
    row = key // n_states
    ptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=n_pairs))])
    return MarkovTransitions(n_actions, ptr, key % n_states, count / np.maximum(seen, 1)[row])


class LatentModel:
    """A finite random model together with the controller it is meant for.

    - ``transitions``: :math:`\\bar P(z' \\mid z, a)`, a :class:`~ddma.core.MarkovTransitions`;
    - ``policy``: :math:`\\bar\\pi(a \\mid z)`, an array (states, actions) with rows that sum to 1;
    - ``rewards``: :math:`\\bar R(z, a)`, the same shape, or None.
    """

    def __init__(self, transitions: MarkovTransitions, policy, rewards=None):
        if not isinstance(transitions, MarkovTransitions):
            raise TypeError("transitions must be MarkovTransitions")
        shape = (transitions.n_states, transitions.n_inputs)
        policy = np.asarray(policy, float)
        if policy.shape != shape or not np.all(policy >= 0):
            raise ValueError(f"policy must hold probabilities, shape {shape}")
        if not np.allclose(policy.sum(axis=1), 1.0, rtol=0, atol=1e-9):
            raise ValueError("every row of policy must sum to 1")
        if np.any((policy > 0) & ~transitions.enabled_mask):
            raise ValueError("the policy picks an action that the model does not allow")
        self.transitions, self.policy = transitions, policy
        self.rewards = None if rewards is None else np.asarray(rewards, float)
        if self.rewards is not None and (
            self.rewards.shape != shape or not np.all(np.isfinite(self.rewards))
        ):
            raise ValueError(f"rewards must be finite numbers, shape {shape}")
        ptr, idx, self._prob = transitions.table()
        # increasing, because the successors of a pair are: probability() searches in it
        self._rows = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
        self._key = self._rows * transitions.n_states + idx

    @property
    def n_states(self) -> int:
        """Number of latent states."""
        return self.transitions.n_states

    @property
    def n_actions(self) -> int:
        """Number of latent actions."""
        return self.transitions.n_inputs

    def probability(self, z, a, z_next) -> np.ndarray:
        """:math:`\\bar P(z' \\mid z, a)` for arrays of codes."""
        z, z_next = _codes(z, self.n_states, "z"), _codes(z_next, self.n_states, "z_next")
        a = _codes(a, self.n_actions, "a")
        key = (z * self.n_actions + a) * self.n_states + z_next
        at = np.minimum(np.searchsorted(self._key, key), self._key.size - 1)
        return np.where(self._key[at] == key, self._prob[at], 0.0)

    def chain(self) -> MarkovTransitions:
        """The model under its controller: one input, probabilities averaged over
        :math:`\\bar\\pi`."""
        S, A = self.n_states, self.n_actions
        w = self.policy.ravel()[self._rows] * self._prob
        keep = w > 0
        key, back = np.unique(
            (self._rows[keep] // A) * S + self._key[keep] % S, return_inverse=True
        )
        # adding up may round a sum of 1 to just above it
        p = np.minimum(np.bincount(np.ravel(back), weights=w[keep]), 1.0)
        ptr = np.concatenate([[0], np.cumsum(np.bincount(key // S, minlength=S))])
        return MarkovTransitions(1, ptr, key % S, p)

    def reach(self, target, avoid=None, *, horizon=None, discount=None) -> np.ndarray:
        """Probability, per latent state, that the model under its controller reaches ``target``
        without meeting ``avoid`` before (masks; a state in both counts as ``avoid``), within
        ``horizon`` steps, or with ``discount``
        :math:`\\gamma`: the average of :math:`\\gamma^k` over the first time :math:`k`, that is,
        the probability to get there when every step ends the run with probability
        :math:`1 - \\gamma`. Give exactly one of the two."""
        if (horizon is None) == (discount is None):
            raise ValueError("give either horizon or discount")
        chain = self.chain()
        if discount is None:
            return chain.reach_avoid_probability(target, avoid, horizon).lower
        g = _discount(discount)
        S = self.n_states
        T = np.asarray(target, bool)
        A = np.zeros(S, bool) if avoid is None else np.asarray(avoid, bool)
        if T.shape != (S,) or A.shape != (S,):
            raise ValueError(f"target and avoid must be masks of length {S}")
        goal = T & ~A
        return self._fixed_point(chain, goal.astype(float), ~T & ~A, g, 0.0)

    def returns(self, discount: float) -> np.ndarray:
        """Average discounted sum of the rewards, :math:`\\bar V(z) = \\sum_t \\gamma^t
        \\bar R(z_t, a_t)`, per latent state."""
        if self.rewards is None:
            raise ValueError("this model has no rewards")
        r = (self.policy * self.rewards).sum(axis=1)
        free = np.ones(self.n_states, bool)
        return self._fixed_point(self.chain(), r, free, _discount(discount), r)

    @staticmethod
    def _fixed_point(chain, V, free, g, r, tol=1e-12):
        """The solution of V = r + g P V at the states ``free``, with V kept elsewhere."""
        r = np.broadcast_to(r, V.shape)
        at = np.flatnonzero(free)
        if at.size <= _DENSE:
            ptr, idx, prob = chain.table()
            row = np.repeat(np.arange(V.size), np.diff(ptr))
            to = np.cumsum(free) - 1  # position of a free state in ``at``
            inner = free[row] & free[idx]
            M = np.eye(at.size)
            np.subtract.at(M, (to[row[inner]], to[idx[inner]]), g * prob[inner])
            V = V.copy()
            V[at] = np.linalg.solve(M, r[at] + g * chain.mean(np.where(free, 0.0, V))[at])
            return V
        # a step that changes V by at most c leaves an error of at most g c / (1 - g)
        while True:
            new = np.where(free, r + g * chain.mean(V), V)
            change, V = float(np.max(np.abs(new - V))), new
            scale = max(1.0, float(np.max(np.abs(V))))
            if g * change <= tol * (1 - g) * scale or change <= 4e-16 * scale:
                return V


def _discount(g) -> float:
    if not 0.0 <= g < 1.0:
        raise ValueError("the discount must lie in [0, 1)")
    return float(g)


# ------------------------------------------------------------------ one-step errors


@dataclass(frozen=True)
class LossBound:
    """An average one-step error: the estimate ``mean`` and the bound ``upper``, which holds with
    probability ``confidence`` over the runs it was computed from (1.0: given, not estimated)."""

    mean: float
    upper: float
    confidence: float = 1.0
    how: str = "given"
    n: int = 0


def _confidence(c) -> float:
    if not 0.0 < c < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return float(np.log(1.0 / (1.0 - c)))


def samples_needed(error: float, confidence: float) -> int:
    """Number of independent draws after which **both** average losses (each in [0, 1]) are within
    ``error``, on both sides, with probability ``confidence``:
    :math:`\\lceil -\\log(\\beta/4) / (2 \\epsilon^2) \\rceil`
    (`delgrange2022distillation`, PAC bounds of Sec. 3; Hoeffding's inequality)."""
    if not error > 0:
        raise ValueError("error must be positive")
    return int(np.ceil((_confidence(confidence) + np.log(4.0)) / (2.0 * error**2)))


def _losses(x):
    x = np.asarray(x, float)
    if x.ndim != 1 or not x.size or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("losses must be a non-empty one-dimensional array with values in [0, 1]")
    return x


def loss_from_draws(losses, confidence: float) -> LossBound:
    """Bound on the average loss from **independent** draws of the long-run state (Hoeffding's
    inequality; `delgrange2022distillation`, PAC bounds of Sec. 3, one-sided for one loss).

    The steps of one run are not independent, however long it is. Then use
    :func:`loss_from_cycles`."""
    x = _losses(losses)
    r = np.sqrt(_confidence(confidence) / (2.0 * x.size))
    return LossBound(float(x.mean()), min(1.0, float(x.mean() + r)), confidence, "draws", x.size)


def loss_from_cycles(losses, cycle, max_length: int, confidence: float) -> LossBound:
    """Bound on the average loss of a system that restarts, from complete independent cycles.

    A cycle is the stretch of a run from one restart to the next. ``cycle`` names, for each entry
    of ``losses``, its cycle; no cycle can be longer than ``max_length`` :math:`= H` steps (for
    example a time limit; it must hold for every run, not only for those seen). With
    :math:`n` cycles, :math:`Z_k` the sum of the losses in cycle :math:`k` and
    :math:`\\tau_k` its length, with probability :math:`1 - \\beta`

    .. math:: L \\le \\Big(\\frac1n \\sum_k Z_k + H \\sqrt{\\log(1/\\beta) / (2n)}\\Big)
              \\Big/ \\frac1n \\sum_k \\tau_k

    [own step, R-0121: Hoeffding's inequality for :math:`Z_k - L \\tau_k`, whose average is 0].
    The number of cycles must be chosen in advance: stopping after a number of *steps* favours
    short cycles."""
    x = _losses(losses)
    _, at, length = np.unique(np.asarray(cycle), return_inverse=True, return_counts=True)
    if np.ravel(at).size != x.size:
        raise ValueError("cycle needs one entry per loss")
    if length.max() > max_length:
        raise ValueError("a cycle is longer than max_length")
    n = length.size
    Z = np.bincount(np.ravel(at), weights=x)
    r = max_length * np.sqrt(_confidence(confidence) / (2.0 * n))
    upper = float((Z.mean() + r) / length.mean())
    return LossBound(float(Z.sum() / x.size), min(1.0, upper), confidence, "cycles", n)


# ------------------------------------------------------------------ gaps


@dataclass(frozen=True, eq=False)
class AverageGap:
    """The average, over the state ``over`` (``"long_run"`` or ``"initial"``), of the difference
    between ``quantity`` on the system and on the finite model, both under the model's
    controller, is at most ``value``. Nothing is claimed for one given state."""

    quantity: str
    value: float
    over: str
    horizon: int | None = None
    discount: float | None = None
    kind: str = field(default="average_gap", init=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "claim", **vars(self)}


@dataclass(frozen=True)
class GapBound:
    """``value``: the bound; ``trivial``: True when it says no more than what is always true
    (a probability gap of 1, or the whole range of the returns); ``guarantee``: the claim."""

    value: float
    trivial: bool
    guarantee: Guarantee

    def share(self, gap: float) -> float:
        """The bounded gaps are averages. All but this share of the states (weighted as in the
        average) have a gap of at most ``gap`` (Markov's inequality)."""
        if not gap > 0:
            raise ValueError("gap must be positive")
        return min(1.0, self.value / gap)


def _bound(loss):
    if isinstance(loss, LossBound):
        return loss
    if not 0.0 <= loss <= 1.0:
        raise ValueError("a loss must lie in [0, 1]")
    return LossBound(float(loss), float(loss))


def _long_run_guarantee(claim, losses, premise, where, note="", own=False):
    assumptions = [
        Assumption("stationary", "the system under the controller has a long-run distribution"),
        premise,
    ]
    how = {loss.how for _, loss in losses}
    if how - {"given"}:
        assumptions.append(Assumption("model_fixed_before", "the runs did not build the model"))
    if "draws" in how:
        assumptions.append(
            Assumption(
                "independent_draws",
                "each loss belongs to an independent draw of the long-run state, their number "
                "fixed in advance; the steps of one run do not",
            )
        )
    if "cycles" in how:
        assumptions.append(
            Assumption(
                "independent_cycles",
                "independent complete cycles, their number fixed in advance, none longer than "
                "max_length",
            )
        )
    for name, loss in losses:
        own = own or loss.how == "cycles"
        assumptions.append(
            Assumption(
                name,
                f"average {name.replace('_', ' ')} at most {loss.upper:.6g}",
                origin="estimated" if loss.confidence < 1.0 else "given",
                confidence=loss.confidence,
                parameters={"how": loss.how, "n": loss.n},
                results=(RESULT,),
            )
        )
    return Guarantee(
        claim,
        assumptions=tuple(assumptions),
        sources=(Citation(SOURCE, where),),
        results=(RESULT,),
        status="new_unproven" if own else "published",
        note=note,
    )


def reach_gap(transition_loss, discount: float) -> GapBound:
    """Bound on the discounted probability to reach a set (without meeting another before):

    .. math:: \\mathbb E_{x \\sim \\xi} |V(x) - \\bar V(\\phi(x))| \\le
              \\frac{\\gamma L_P}{1 - \\gamma}

    with :math:`\\xi` the long-run distribution of the system under the controller
    (`delgrange2022distillation`, value difference bounds of Sec. 3). It holds for all target
    and avoid sets made of latent states. ``transition_loss``: a number :math:`L_P`, or a
    :class:`LossBound`. The bound is below 1 only if :math:`L_P < (1 - \\gamma) / \\gamma`,
    about 0.0101 for :math:`\\gamma = 0.99`."""
    g, L = _discount(discount), _bound(transition_loss)
    value = g * L.upper / (1.0 - g)
    trivial, value = value >= 1.0, min(value, 1.0)
    claim = AverageGap("discounted_reach_avoid", value, "long_run", discount=g)
    premise = Assumption("labels", "target and avoid sets are sets of latent states")
    G = _long_run_guarantee(
        claim, [("transition_loss", L)], premise, "Sec. 3, value difference bounds"
    )
    return GapBound(value, trivial, G)


def bisimulation_gap(
    reward_loss, transition_loss, discount: float, reward_range: float = 1.0
) -> GapBound:
    """Bound on the average distance between a state :math:`x` of the system and the state
    :math:`\\phi(x)` of the model in the bisimulation pseudometric for rewards, the smallest
    :math:`d` with :math:`d(x_1, x_2) = (1 - \\gamma) |R(x_1) - R(x_2)| + \\gamma W_d(P(\\cdot |
    x_1), P(\\cdot | x_2))` (:math:`W_d`: transport cost; both systems under the controller):

    .. math:: \\mathbb E_{x \\sim \\xi}\\, d(x, \\phi(x)) \\le
              L_R + \\frac{\\gamma L_P K_R}{1 - \\gamma}

    (`delgrange2022distillation`, Lemma B.1, with its :math:`K_P = 1`, which always holds).
    Distance 0 means that the two states are bisimilar, and :math:`d / (1 - \\gamma)` bounds the
    difference of their returns. ``reward_range`` is :math:`K_R`, the largest minus the smallest
    average reward :math:`\\sum_a \\bar\\pi(a | z) \\bar R(z, a)` of the model. For the pseudometric
    that compares labels instead of rewards the bound is that of :func:`reach_gap`."""
    g, LR, LP = _discount(discount), _bound(reward_loss), _bound(transition_loss)
    if not 0.0 <= reward_range <= 1.0 + 1e-9:  # averages of rewards are rounded
        raise ValueError("reward_range must lie in [0, 1]")
    reward_range = min(reward_range, 1.0)
    value = LR.upper + g * LP.upper * reward_range / (1.0 - g)
    trivial, value = value >= 1.0, min(value, 1.0)
    G = _long_run_guarantee(
        AverageGap("bisimulation_distance", value, "long_run", discount=g),
        [("reward_loss", LR), ("transition_loss", LP)],
        Assumption("rewards", "all rewards lie in one interval of length 1"),
        "Lemma B.1",
    )
    return GapBound(value, trivial, G)


def return_gap(reward_loss, transition_loss, discount: float, returns) -> GapBound:
    """Bound on the discounted sum of rewards:

    .. math:: \\mathbb E_{x \\sim \\xi} |V(x) - \\bar V(\\phi(x))| \\le
       \\frac{L_R + \\gamma L_P (\\max \\bar V - \\min \\bar V)}{1 - \\gamma}.

    Rewards lie in :math:`[-\\frac12, \\frac12]`, or another interval of length 1.
    ``returns`` is :math:`\\bar V` for all latent states (:meth:`LatentModel.returns`). The
    source prints :math:`\\min(R_{\\max} / (1 - \\gamma), K_R / (1 - \\gamma K_P))` in place of
    :math:`\\max \\bar V - \\min \\bar V`. Its first branch is too small by a factor of up to 2:
    returns lie between :math:`\\pm R_{\\max} / (1 - \\gamma)`, a range of twice that (R-0121 has
    a system with two states that breaks the printed bound)."""
    g, LR, LP = _discount(discount), _bound(reward_loss), _bound(transition_loss)
    V = np.asarray(returns, float)
    if V.ndim != 1 or not V.size or not np.all(np.isfinite(V)):
        raise ValueError("returns must be a non-empty one-dimensional array")
    span = float(V.max() - V.min())
    value = (LR.upper + g * LP.upper * span) / (1.0 - g)
    claim = AverageGap("discounted_return", value, "long_run", discount=g)
    G = _long_run_guarantee(
        claim,
        [("reward_loss", LR), ("transition_loss", LP)],
        Assumption("rewards", "all rewards lie in one interval of length 1"),
        "Sec. 3, value difference bounds, constant corrected",
        note="the printed constant K_V is replaced by the range of the model's returns (R-0121)",
        own=True,
    )
    return GapBound(value, value >= 1.0 / (1.0 - g), G)


def path_gap(
    match, run, confidence: float, *, horizon=None, discount=None, finished=None, n_runs=None,
) -> GapBound:  # fmt: skip
    """Bound on the difference of the probability of **any** property of the path of latent
    states and actions, from the initial states, over ``horizon`` steps or up to a random end
    with ``discount`` (every step is the last with probability :math:`1 - \\gamma`).

    - ``match``: per step of every run the probability the model gave to what happened,
      :math:`m_t = \\bar P(z_{t+1} \\mid z_t, a_t)` (:meth:`LatentModel.probability`), in the order
      of time. If the true probability :math:`p(z_{t+1} \\mid x_t, a_t)` is known,
      :math:`\\min(1, \\bar P / p)` gives a smaller bound;
    - ``run``: names the run of each step. The runs are independent, start from the initial
      distribution, and use the controller of the model;
    - ``finished``: the names of the runs that ended because the path stands still from there on, in
      the system and in the model (:math:`m_t = 1`). Every other run counts as lost after its last
      step;
    - ``n_runs``: how many runs were started. Needed if some ended before their first step, which
      cannot be seen in ``run``; they count as lost.

    With :math:`X = \\prod_{t<N} m_t` (or its average over the random end), :math:`n` runs and
    probability :math:`1 - \\beta`,

    .. math:: |\\Pr(\\varphi) - \\overline{\\Pr}(\\varphi)| \\le 1 - \\frac1n \\sum_k X_k +
              \\sqrt{\\log(1/\\beta) / (2n)}

    for all properties :math:`\\varphi` at once [own step, R-0121]. For a single property it is on
    average no better than counting how often the runs have it; it pays when many are asked.
    ``horizon``, ``discount`` and the number of runs are chosen before the runs are drawn."""
    if (horizon is None) == (discount is None):
        raise ValueError("give either horizon or discount")
    m = _losses(match)
    names, at, length = np.unique(np.asarray(run), return_inverse=True, return_counts=True)
    at = np.ravel(at)
    if at.size != m.size:
        raise ValueError("run needs one entry per step")
    done = np.zeros(names.size, bool) if finished is None else np.isin(names, finished)
    order = np.argsort(at, kind="stable")
    n = names.size if n_runs is None else int(n_runs)
    if n < names.size:
        raise ValueError("n_runs is smaller than the number of runs given")
    X = np.zeros(n)
    end = np.cumsum(length)
    if discount is None:
        N, g = int(horizon), None
        if N != horizon or N < 0:
            raise ValueError("horizon must be a non-negative integer")
    else:
        N, g = None, _discount(discount)
    for k in range(names.size):
        s = np.concatenate([[1.0], np.cumprod(m[order[end[k] - length[k] : end[k]]])])
        if g is None:
            X[k] = s[N] if N < s.size else (s[-1] if done[k] else 0.0)
        else:
            w = g ** np.arange(s.size)
            X[k] = (1.0 - g) * float(w @ s) + (g**s.size * s[-1] if done[k] else 0.0)
    r = np.sqrt(_confidence(confidence) / (2.0 * n))
    value = min(1.0, float(1.0 - X.mean() + r))
    G = Guarantee(
        AverageGap("latent_path_probability", value, "initial", N, g),
        assumptions=(
            Assumption(
                "independent_runs",
                "independent runs of the model's controller from the initial distribution; their "
                "number and the number of steps (or discount) fixed in advance, every started run "
                "counted",
            ),
            Assumption(
                "finished_stand_still",
                "after a run listed as finished, the latent state no longer changes in the system "
                "or in the model",
            ),
            Assumption("model_fixed_before", "the runs were not used to build the model"),
        ),
        confidence=confidence,
        status="new_unproven",
        results=(RESULT,),
        note="own step: product of the one-step matches (R-0121)",
    )
    return GapBound(value, value >= 1.0, G)
