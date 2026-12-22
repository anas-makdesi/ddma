# Finite stochastic models

A finite abstraction without probabilities says where the system *can* go. With random noise
one can say more: *how likely* each landing is. ddma's core stores this as a **set of
probability distributions for each state and input**, and computes the probability of staying
safe, or of reaching a target, within $N$ steps (new in wave 6; theory page
[R-0089](../theory/R-0089.md)).

In every step the controller picks an input, an adversary picks a distribution from the set
$\Gamma(q, p)$, and the next state is drawn from it. The adversary stands for what the model
does not know, such as where in its cell the state is.

## Three forms

| Form | $\Gamma(q, p)$ | Source |
|---|---|---|
| {class}`~ddma.core.MarkovTransitions` | one distribution | Markov decision process |
| {class}`~ddma.core.IntervalTransitions` | all distributions between a lower and an upper bound per next state | `givan2000bounded`; `lahijanian2015formal`, Def. 5 |
| {class}`~ddma.core.SetValuedTransitions` | a fixed probability per cluster of states, any landing inside the cluster | `gracia2025beyond`, Def. 6 |

Why intervals are not enough: say the noise has two halves. The first lands in state 0 or 1,
the second in state 2 or 3, and only 2 and 3 are good.

```python
from ddma.core import SetValuedTransitions

model = SetValuedTransitions.from_clusters([[[(0.5, [0, 1]), (0.5, [2, 3])]]] * 4)
good = [False, False, True, True]
model.reach_avoid_probability(good, horizon=1).lower  # [0.5, 0.5, 1, 1]

wide, looser = model.to_intervals()  # looser is True
wide.reach_avoid_probability(good, horizon=1).lower  # [0, 0, 1, 1]
```

With intervals, "each state between 0 and 0.5" allows a distribution that misses the good
states completely.

**Your abstractions without probabilities are a special case.**
`SetValuedTransitions.from_transitions(as_finite(abstraction))` allows *all* distributions on
the listed successors. The lowest probability for $N$ steps is then 1 exactly where the
controller wins within $N$ steps and 0 elsewhere. For $N$ at least the number of rounds of
ddma's fixed points these are today's winning sets; the tests check this on random models and
on a learned abstraction.

## Solving

```python
r = model.safety_probability(safe, horizon=10)
r = model.reach_avoid_probability(target, avoid, horizon=10)
r.lower  # the controller found succeeds at least this often, per initial state
r.upper  # no controller succeeds more often
r.policy  # (10, states): the input per step and state, -1 where none is needed
```

The best controller depends on the step. `policy=` evaluates a given controller instead, for
example `r.policy`, to see how often it can succeed at best. A state without an enabled input
fails as soon as a step has to be taken from it.

What the numbers do and do not say:

- They are probabilities **of the finite model**. A statement about a real system needs a
  relation between the two: {doc}`random-guarantees`.
- They hold for $N$ steps. There is no infinite-horizon solver yet, on purpose: a state that
  stays safe with probability 0.999 per step is safe for 100 steps with probability 0.905, but
  for ever with probability 0.
- The probability that the *system* succeeds is not the confidence in a *model* learned from
  data. ddma keeps the two apart (Concepts page, Stochastic systems).
- They are computed in double precision, without outward rounding.

## A form of your own

All solvers ask a model one question: the lowest and the highest mean of a value over
$\Gamma(q, p)$. A subclass of {class}`~ddma.core.StochasticTransitions` that answers it
(`mean`), with `n_states`, `n_inputs`, `enabled_mask` and `support`, gets both solvers and a
widening to intervals. `tests/test_finite_stochastic.py` does this for all distributions within
a given total variation of a nominal one. The sets of different pairs must be independent; sets
linked across states do not fit.

## Outside solvers

```python
from ddma.tools.probabilistic import solve_with_intervalmdp, to_interval_model

out = to_interval_model(model)  # out.looser: intervals may allow more than the model
s = solve_with_intervalmdp(out.model, reach=out.mask(target), avoid=out.mask(avoid), horizon=10)
s.value[: model.n_states]  # r.lower, or a bound below it when out.looser
```

The table needs an action in every state, so states without an enabled input get a move to an
extra last state (`out.sink`). For safety put it in the set to avoid: `out.mask(unsafe, True)`.
{func}`~ddma.tools.probabilistic.from_interval_model` goes the other way.

## Checks

- Both means agree with linear programs built from the definition of each set.
- The three-state example of `mathiesen2024intervalmdp` (Sec. 3.1) gives the values printed in
  the tool's documentation for 10 steps, 0.95977160640 and 0.9710050144.
- Examples 1 and 2 of `gracia2025beyond` (Fig. 1): the interval bounds of Fig. 1b, and the
  probability 1/5 of entering $s_5$ or $s_6$, which the interval model loses.
- For one distribution per pair, the best probability equals the best over all step-dependent
  controllers, found by enumeration.
- NumPy and the compiled kernel return the same bits.
- IntervalMDP.jl gives the same values, or valid bounds when a model was widened to intervals
  (`tests/test_stochastic_convert.py`; runs in the workflow `outside-tools-intervalmdp.yml`).
