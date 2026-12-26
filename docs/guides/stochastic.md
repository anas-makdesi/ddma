# Finite stochastic models

A finite abstraction without probabilities says where the system *can* go. With random noise
one can say more: *how likely* each landing is. ddma's core stores this as a **set of
probability distributions for each state and input**, and computes the probability of staying
safe, or of reaching a target, within $N$ steps or without a time limit, or the expected cost of
a run (new in wave 6; theory pages [R-0089](../theory/R-0089.md),
[R-0094](../theory/R-0094.md) and [R-0095](../theory/R-0095.md)).

In every step the controller picks an input, an adversary picks a distribution from the set
$\Gamma(q, p)$, and the next state is drawn from it. The adversary stands for what the model
does not know, such as where in its cell the state is.

## Four forms

| Form | $\Gamma(q, p)$ | Source |
|---|---|---|
| {class}`~ddma.core.MarkovTransitions` | one distribution | Markov decision process |
| {class}`~ddma.core.FactoredTransitions` | one distribution, kept as a product of small tables, one per part of a network | `soudjani2015dynamic`; `boutilier2000stochastic` |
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
- The probability that the *system* succeeds is not the confidence in a *model* learned from
  data. ddma keeps the two apart (Concepts page, Stochastic systems).
- They are computed in double precision, without outward rounding.

## Networks: one small table per part

In a network, the next state of a part depends only on its own input and on the parts it listens to. Two parts with two states each, where the second one listens to the first:

```python
import numpy as np
from ddma.core import FactoredTransitions

first = np.array([[[0.9, 0.1]], [[0.2, 0.8]]])  # [own state, input, next state]
second = np.array(
    [[[[0.9, 0.1]], [[0.5, 0.5]]], [[[0.6, 0.4]], [[0.0, 1.0]]]]
)  # [first, own, input, next]
network = FactoredTransitions([first, second], parents=[(0,), (0, 1)], outside=False)
network.safety_probability([True, True, True, False], horizon=3).lower[0]  # 0.897
```

State number 3 is "both parts in state 1". For a ring of four parts with 40 cells and 3 inputs each, the small tables hold 768,000 numbers and the full table would hold $5 \cdot 10^{14}$. One step on its 2.56 million states takes a few seconds ([R-0227](../theory/R-0227.md)). The number of states still grows with every part, so this is for about four or five parts. Goals without a time limit and temporal logic write the full table out, so they work only for small models. `examples/five_rooms.py` is a complete example, for {doc}`networks of random systems </methods/lavaei2021compositional>`.

## Without a time limit

```python
r = model.safety_probability(safe, horizon=None)
r = model.reach_avoid_probability(target, avoid, horizon=None)
r.lower  # the controller found succeeds at least this often
r.limit  # no controller can guarantee more than this
r.upper  # no controller succeeds more often, even with a helpful adversary
r.policy  # (states,): the same input at every step
```

Repeating the $N$-step computation until little changes is not safe. A state that stays safe with
probability 0.999 per step is safe for 100 steps with probability 0.905, but for ever with
probability 0; one step changes the value by less than 0.001. ddma returns 0 here.

So ddma first computes a candidate and then **checks** it, and only the check carries the claim
(`chatterjee2025certificates` for Markov decision processes; R-0095). If a check fails, the
answer is the trivial bound 0 or 1. The best guarantee lies between `lower` and `limit`. In the
tests they are less than $10^{-8}$ apart; the gap grows with the expected number of steps, by
about $10^{-12}$ per step. The solver needs SciPy (`pip install 'ddma[lp]'`).

**"Find the states that are won for certain, then reach them" is not enough.** It is a common
recipe, correct for Markov decision processes. With an adversary that can switch a transition
off (a lower bound of 0) it can lose probability. In the example of `bahmani2026automata`
(Fig. 1, left), read here as a safety problem, one input lets the adversary choose between
staying, which is safe, and a move that is lost with probability 1/3. It guarantees 2/3. But the
adversary can stay for ever, so this input never forces the run into a state that is won for
certain; the recipe takes the other input and guarantees only 1/3. ddma's solver returns 2/3.

## Temporal logic goals

A goal such as "visit A and B again and again, and never C" is given as a deterministic automaton,
as for models without probabilities ({doc}`games`, {doc}`specifications`).
{func}`~ddma.synthesis.stochastic.automaton_probability` finds a controller and bounds on the
probability that the goal is met, without a time limit (theory page
[R-0103](../theory/R-0103.md)). Here the example from above, with the goal "visit state 1 or 3
again and again":

```python
from ddma.core import SetValuedTransitions, read_hoa
from ddma.synthesis.stochastic import automaton_probability

model = SetValuedTransitions.from_clusters(
    [
        [[(2 / 3, [3]), (1 / 3, [2])], []],  # state 0: one input
        [[(1.0, [0, 1])], [(1 / 3, [3]), (2 / 3, [2])]],  # state 1: wait, or take the risk
        [[(1.0, [2])], []],  # the bad end
        [[(1.0, [3])], []],  # the good end
    ]
)
again = read_hoa("""HOA: v1
States: 1
Start: 0
AP: 1 "good"
Acceptance: 1 Inf(0)
--BODY--
State: 0
[0] 0 {0}
[!0] 0
--END--""")
r = automaton_probability(model, again, {"good": [0, 1, 0, 1]})
r.lower  # [2/3, 2/3, 0, 1]
r.limit  # the same: no controller guarantees more
r.policy  # (states, memory): input 0 in state 1
```

- **Any deterministic automaton** in the HOA format works, whatever its acceptance condition
  (Büchi, Rabin, Streett, parity, ...). Formulas are translated by outside tools.
- **Labels may be open.** With a {class}`~ddma.core.CellLabels` whose cell is only partly inside a
  set, the adversary decides at every visit, so the guarantee holds either way.
- **Memory.** The controller remembers the state of `r.automaton`; start with 0 and update it
  with `r.next_memory(memory, propositions, input)` after every step.
- **Bounds.** The search follows `asadi2026quantitative`; the bounds are checked afterwards and do
  not depend on it. In the tests `limit - lower` is below $10^{-8}$.
- For a system with a real state, {func}`~ddma.synthesis.random_goals.automaton_bounds` carries the
  bounds over ({doc}`random-guarantees`).
- A model of your own also needs `embedded` (the product with an automaton), or `numbered` and `input_pieces` when its inputs are vectors.

## Expected cost

Instead of a probability, the controller can minimise what a run costs *on average*. Take the
costs of {class}`~ddma.core.FiniteCosts`: a running cost per step and a terminal cost where the
run stops. {func}`~ddma.core.expected_cost` finds the best controller for $N$ steps (theory page
[R-0094](../theory/R-0094.md)). It is the average of the **total** cost of a run, not a long-run
average per step.

Say one step costs 1 and reaches the target with probability 1/2, and missing the target
after 3 steps costs 100:

```python
from ddma.core import FiniteCosts, MarkovTransitions, expected_cost

coin = MarkovTransitions.from_dense([[[0.5, 0.5]], [[0, 1]]])  # state 1 is the target
r = expected_cost(coin, FiniteCosts([100, 0], [[1], [1]]), horizon=3)
r.upper  # [14.25, 0]: 1 + 1/2 + 1/4 steps on average, plus 100 with probability 1/8
r.policy  # an input per step and state, -1 to stop
```

- **`upper` is the guarantee here** (a small cost is good): the controller found costs at most
  this on average, whatever the adversary does. No controller can cost less than `lower`.
- **An infinite price needs certainty.** The worst-case costs use `inf` outside the target
  ({doc}`../methods/reissig2019optimal`). Here that makes the average `inf` as soon as the target
  can be missed with any positive probability. Use a finite price, such as the 100 above.
- **Stopping.** By default the controller may stop early and pay the terminal cost, as in the
  worst-case solvers. `may_stop=False` makes every run last exactly $N$ steps.
- **Without probabilities** (`SetValuedTransitions.from_transitions`) `upper` is the worst-case
  cost of {func}`~ddma.core.value_iteration` for the same horizon.
- **Input vectors.** For a model of {func}`~ddma.core.vector_input_abstraction` give the costs as
  {class}`~ddma.core.InputCosts`; `horizon=None` then goes on until the run ends ({doc}`random-guarantees`,
  section on costs).
- With costs of 0 and 1 the reach-avoid probability comes back as 1 minus the cost (R-0094,
  item 5).

## A form of your own

With numbered inputs all solvers ask a model one question: the lowest and the highest mean of a value over
$\Gamma(q, p)$. A subclass of {class}`~ddma.core.StochasticTransitions` that answers it
(`mean`), with `n_states`, `n_inputs`, `enabled_mask` and `support`, gets all solvers for $N$
steps and a widening to intervals. Without a time limit it also needs `extreme` (the distribution
that attains the mean) and `confined` (can the next state stay in a given set for certain?).
`tests/test_finite_stochastic.py` does this for all distributions within
a given total variation of a nominal one. The sets of different pairs must be independent; sets
linked across states do not fit.

If the inputs are not numbered, derive from {class}`~ddma.core.StochasticModel` instead. Its N-step solvers ask
{meth}`~ddma.core.StochasticModel.best_input`: for these values of the next states, what is the best input in each
state, which mean does it guarantee, and which mean does no input exceed? The answer may miss the best input a little. The
solvers then return `limit` beside `lower`: no controller guarantees more than `limit`
({doc}`R-0137 </theory/R-0137>`). For goals without a time limit it also needs
{meth}`~ddma.core.StochasticModel.numbered`: the model with a few given inputs as a finite one.

## When the controller does not see the state

All controllers on this page see the state of the model. If yours sees only a reading that can be wrong with some probability, see {doc}`noisy-readings`.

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

## Inputs from a continuous set

The models above number their inputs. When the bounds on the probabilities are affine or quadratic functions of an
input vector, {mod}`ddma.methods.continuous_inputs` finds the best input from the whole set, for
safety, reach-avoid and expected rewards within $N$ steps
({doc}`Delimpaltadakis et al. 2023 </methods/delimpaltadakis2023interval>`).
{class}`~ddma.methods.continuous_inputs.ContinuousInputTransitions` is such a model for the core solvers. Its
controllers hold input vectors, with the shape `(N, |Q|, m)`, and a controller of your own is evaluated the same way:

```python
import numpy as np
from ddma.core import Box
from ddma.methods.continuous_inputs import ContinuousInputTransitions, QuadraticBounds

# two states; staying in state 0 has probability at least 0.9 - (a - 0.3)^2
c0 = np.array([[0.81, 0.0], [0.0, 1.0]])
c1, c2 = np.zeros((2, 2, 1)), np.zeros((2, 2, 1))
c1[0, 0], c2[0, 0] = 0.6, -2.0
bounds = QuadraticBounds(Box([0], [1]), (c0, c1, c2), (np.ones((2, 2)), np.zeros((2, 2, 1))))
model = ContinuousInputTransitions(bounds)
best = model.safety_probability([True, False], 5)
best.lower[0], best.policy[0, 0]  # 0.9**5 = 0.590, input 0.3
model.safety_probability([True, False], 5, policy=np.full((2, 1), 0.5)).lower[0]  # 0.86**5 = 0.470
```

Without a time limit (`horizon=None`) the controller holds one input vector per state, the same at every step:

```python
model.safety_probability([True, False], None).limit[0]  # 2e-11; the true value is 0
r = model.reach_avoid_probability([False, True], None, None)
r.lower[0], r.policy.shape  # 0.0, (2, 1): leaving state 0 is allowed, but not guaranteed
```

`lower` holds for that controller. That no input of the whole set does better than `limit` is checked afterwards, as for
numbered inputs ({doc}`R-0142 </theory/R-0142>`). Where a run can circle for ever, the search over a continuous set may be
too inexact for this check; then `limit` or `upper` is 1 there.

For a real system with input vectors see {doc}`random-guarantees`, also for temporal logic ([R-0288](../theory/R-0288.md)) and for costs ([R-0289](../theory/R-0289.md)). For the models of this section costs and temporal logic still need numbered inputs.
{func}`~ddma.methods.continuous_inputs.frozen_model` turns the inputs of a controller into numbers for those solvers.

{class}`~ddma.methods.continuous_inputs.MixedInputs` is for inputs that are drawn at random, with
probabilities that the controller chooses from a polytope.

## Checks

- Temporal logic: Example 1 of `bahmani2026automata`, the running example of
  `asadi2026qualitative` (Fig. 1), all controllers with the automaton's memory against all
  adversaries that choose a corner of the set, by enumeration, for eight acceptance conditions;
  the solver for games without probabilities; and PRISM on interval models with positive lower
  bounds (`tests/test_prism.py`; runs in the workflow `outside-tools-prism.yml`).
- Expected cost: Example 1.3.2 of `bertsekas2017dynamic` (inventory control), all nine printed
  costs and orders (`reproductions/book2017_bertsekas_inventory.py`); the best over all
  controllers, each evaluated run by run; and all vertices of random interval sets.
- Both means agree with linear programs built from the definition of each set.
- The three-state example of `mathiesen2024intervalmdp` (Sec. 3.1) gives the values printed in
  the tool's documentation for 10 steps, 0.95977160640 and 0.9710050144.
- Examples 1 and 2 of `gracia2025beyond` (Fig. 1): the interval bounds of Fig. 1b, and the
  probability 1/5 of entering $s_5$ or $s_6$, which the interval model loses.
- For one distribution per pair, the best probability equals the best over all step-dependent
  controllers, found by enumeration.
- NumPy and the compiled kernel return the same bits.
- Without a time limit: both examples of Fig. 1 of `bahmani2026automata`, ruin probabilities of
  random walks, all stationary controllers against all stationary adversaries by enumeration,
  long horizons on random models, and ddma's winning sets on a learned abstraction.
- Input vectors without a time limit: a formula for the best input, random models against a grid of inputs and against 200
  steps, and searches that miss the best input on purpose (`tests/test_unlimited_inputs.py`).
- IntervalMDP.jl gives the same values, or valid bounds when a model was widened to intervals
  (`tests/test_stochastic_convert.py`; runs in the workflow `outside-tools-intervalmdp.yml`).
